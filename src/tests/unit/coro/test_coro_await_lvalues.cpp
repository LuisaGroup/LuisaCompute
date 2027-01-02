// Shared parent storage, value snapshots and projected references.
#include "ut/ut.hpp"
#include "coro_test_env.h"

#include <algorithm>
#include <array>
#include <type_traits>
#include <luisa/luisa-compute.h>
#include <luisa/coro/schedulers/persistent_threads.h>
#include <luisa/coro/schedulers/state_machine.h>
#include <luisa/coro/schedulers/wavefront.h>
#include <luisa/dsl/coro_func.h>
#include <luisa/dsl/sugar.h>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::coro;
using namespace boost::ut;
using namespace boost::ut::literals;

struct AsyncArrays {
    std::array<uint, 4u> a;
    std::array<uint, 4u> b;
};
LUISA_STRUCT(AsyncArrays, a, b) {};

struct AsyncTransform {
    float4x4 transform;
    float4x4 inverse;
    float4 offset;
    uint limit;
};
LUISA_STRUCT(AsyncTransform, transform, inverse, offset, limit) {};

struct AsyncScalars {
    float transform;
    float inverse;
    float4 offset;
    uint limit;
};
LUISA_STRUCT(AsyncScalars, transform, inverse, offset, limit) {};

static auto continuation_layout(const auto &task) {
    // Count actual storage and cut I/O even after scalarization.
    auto &graph = task.graph();
    auto domain_frame = [&](size_t id) -> const CoroFrameDesc & {
        return id == 0u ? task.frame_desc() : graph.frame_domain(id).frame_desc;
    };
    luisa::vector<size_t> layout;
    for (size_t d = 0u; d < std::max<size_t>(1u, graph.frame_domain_count()); ++d) {
        layout.emplace_back(domain_frame(d).frame_type()->size());
    }
    for (const auto &node : graph.nodes()) {
        const auto &frame = domain_frame(node.domain_id);
        auto bytes = [&](auto fields) {
            size_t n = 0u;
            for (auto i : fields) { n += frame.frame_field_type(i)->size(); }
            return n;
        };
        layout.emplace_back(bytes(node.input_field_span()));
        layout.emplace_back(bytes(node.output_field_span()));
        layout.emplace_back(bytes(node.relocation_field_span()));
    }
    return layout;
}

static bool continuation_reads_lane(Function fn) {
    for (auto var : fn.builtin_variables()) {
        if (var.tag() == Variable::Tag::WARP_LANE_ID) { return true; }
    }
    for (const auto &callee : fn.custom_callables()) {
        if (continuation_reads_lane(callee->function())) { return true; }
    }
    return false;
}

void test_await_projections();

void test_await_lvalues(Device &device, Stream &stream) {
    test_await_projections();
    using luisa::test::coro_test::ScopedEnvVar;

    "await_inline_placement_distinguishes_cached_graphs"_test = [&] {
        // Same source site, names and instructions. Only the placement changes.
        auto build = [](uint mask) {
            return Coroutine<void(Buffer<uint>)>{[mask](BufferUInt out) {
                UInt lane = dispatch_id().x;
                UInt left = 0u, right = 0u;
                auto a = [&] { $suspend("a_wait"); left = lane + 1u; };
                auto b = [&] { $suspend("b_wait"); right = lane + 2u; };
                dsl::await_() % [&] {
                    if (mask & 1u) { dsl::async_inline_("a", a); }
                    else { dsl::async_("a", a); }
                    if (mask & 2u) { dsl::async_inline_("b", b); }
                    else { dsl::async_("b", b); }
                };
                out.write(lane, left + right);
            }};
        };
        for (auto mask : {1u, 2u, 3u, 2u, 1u}) {
            auto task = build(mask);
            const auto &graph = task.graph();
            expect(graph.spawn_edge_count() == (mask == 3u ? 0u : 1u)) << fatal;
            expect((graph.node_by_name("a_wait", 0u) != nullptr) == bool(mask & 1u));
            expect((graph.node_by_name("b_wait", 0u) != nullptr) == bool(mask & 2u));
        }
    };

    "await_ready_inline_prefix_does_not_spill_across_admission"_test = [&] {
        // Match an explicitly sequenced producer, including its input set.
        // The independent child must still suspend and publish once.
        auto build = [](uint mode) {
            return Coroutine<void(Buffer<uint>, Buffer<uint>)>{[mode](BufferUInt in, BufferUInt out) {
                UInt lane = dispatch_id().x;
                Local<uint> table{19u};
                for (uint i = 0u; i < 19u; ++i) { table[i] = in.read(lane) + i; }
                UInt value = 0u, side = 0u;
                auto commit = [&] {
                    value = table[lane % 19u];
                    $if ((lane & 1u) != 0u) { value += 3u; };
                };
                if (mode == 0u) { commit(); value += 2u; }
                $await {
                    if (mode == 1u || mode == 3u) {
                        $async_inline("commit") {
                            commit();
                            if (mode == 1u) { value += 2u; }
                        };
                    }
                    $async("other") {
                        $suspend("visibility");
                        out.atomic(lane).fetch_add(1u);
                        side = lane * 5u;
                    };
                    if (mode == 2u) { $async_inline("commit") { commit(); value += 2u; }; }
                    if (mode == 3u) { $async_inline("finish") { value += 2u; }; }
                };
                out.write(lane, value + side + out.read(lane));
            }};
        };
        constexpr uint count = 59u;
        auto inputs = device.create_buffer<uint>(count);
        auto outputs = device.create_buffer<uint>(count);
        luisa::vector<uint> input(count), output(count);
        for (uint i = 0u; i < count; ++i) { input[i] = i * 13u + 7u; }
        size_t spills = 0u;
        for (uint mode : {0u, 1u, 2u, 3u}) {
            auto task = build(mode);
            const auto &graph = task.graph();
            expect(graph.spawn_edge_count() == 1u) << fatal;
            const auto &site = graph.spawn_edge(0u);
            expect(site.jobs.size() == 1u && site.jobs.front().name == "other") << fatal;
            expect(graph.node_by_name("visibility", site.jobs.front().child_domain_id) != nullptr);
            expect(!site.has_stolen_job) << mode;
            const auto *edge = graph.edge(site.from_node_index, site.after_spawn_node_index);
            expect(edge != nullptr) << mode;
            if (edge != nullptr) {
                if (mode == 0u) { spills = edge->store_fields.size(); }
                expect(edge->store_fields.size() == spills) << mode;
                expect(spills < 19u);
            }
            WavefrontCoroSchedulerConfig cfg;
            cfg.thread_count = 7u;
            cfg.child_frame_capacity = 2u;
            WavefrontCoroScheduler wave{device, task, cfg};
            std::fill(output.begin(), output.end(), 0u);
            stream << inputs.copy_from(input.data()) << outputs.copy_from(output.data());
            stream << wave(inputs, outputs).dispatch(count);
            stream << outputs.copy_to(output.data()) << synchronize();
            for (uint i = 0u; i < count; ++i) {
                expect(output[i] == input[i] + i % 19u + (i & 1u) * 3u + 5u * i + 3u) << mode << i;
            }
        }
    };

    "await_inline_keeps_marked_components_in_the_parent"_test = [&] {
        // The unmarked task is first. The two pinned tasks have disjoint
        // outputs. Neither source order nor a data dependency pins them.
        Coroutine<void(Buffer<uint>, Buffer<uint>)> task = [](BufferUInt out, BufferUInt counts) {
            UInt lane = dispatch_id().x;
            UInt x = 2u, y = 3u;
            $await {
                $async("observer") {
                    $suspend("observe");
                    counts.atomic(lane).fetch_add(1u);
                };
                $async_inline("a") {
                    $suspend("inline_a");
                    x = lane + 7u;
                };
                $async_inline("b") {
                    $await {
                        $async_inline("nested") {
                            $suspend("inline_b");
                            y = 2u * lane + 3u;
                        };
                    };
                };
            };
            out.write(lane, x + y + counts.read(lane));
        };
        const auto &graph = task.graph();
        expect(graph.spawn_edge_count() == 1u) << fatal;
        const auto &edge = graph.spawn_edge(0u);
        expect(edge.has_stolen_job);
        expect(edge.jobs.size() == 1u) << fatal;
        expect(edge.jobs.front().name == "observer");
        expect(graph.node_by_name("observe", edge.jobs.front().child_domain_id) != nullptr);
        expect(graph.node_by_name("inline_a", 0u) != nullptr);
        expect(graph.node_by_name("inline_b", 0u) != nullptr);
        constexpr uint count = 47u;
        auto out = device.create_buffer<uint>(count);
        auto counts = device.create_buffer<uint>(count);
        luisa::vector<uint> hits(count, 0u), values(count, ~0u);
        WavefrontCoroSchedulerConfig cfg;
        cfg.thread_count = 7u;
        cfg.child_frame_capacity = 2u;
        WavefrontCoroScheduler wave{device, task, cfg};
        stream << counts.copy_from(hits.data()) << out.copy_from(values.data());
        stream << wave(out, counts).dispatch(count);
        stream << counts.copy_to(hits.data()) << out.copy_to(values.data()) << synchronize();
        for (uint i = 0u; i < count; ++i) {
            expect(values[i] == 3u * i + 11u) << i;
            expect(hits[i] == 1u) << i;
        }
    };

    "await_inline_preserves_dependency_order_and_real_suspension"_test = [&] {
        Coroutine<void(Buffer<uint>)> task = [](BufferUInt out) {
            UInt lane = dispatch_id().x;
            UInt value = lane + 1u;
            $await {
                $async("dependent") { value *= 3u; };
                $async_inline("add") {
                    $suspend("mid_add");
                    value += 7u;
                };
            };
            dsl::await_() % [&] {
                dsl::async_inline_("scale", [&] { value *= 2u; });
                dsl::async_inline_("finish", [&] {
                    $suspend("mid_finish");
                    value += 1u;
                });
            };
            out.write(lane, value);
        };
        const auto &graph = task.graph();
        expect(graph.spawn_edge_count() == 0u);
        expect(graph.join_edge_count() == 0u);
        expect(graph.node_by_name("mid_add", 0u) != nullptr);
        expect(graph.node_by_name("mid_finish", 0u) != nullptr);
        constexpr uint count = 29u;
        auto out = device.create_buffer<uint>(count);
        luisa::vector<uint> values(count, ~0u);
        WavefrontCoroSchedulerConfig cfg;
        cfg.thread_count = 5u;
        WavefrontCoroScheduler wave{device, task, cfg};
        stream << out.copy_from(values.data());
        stream << wave(out).dispatch(count);
        stream << out.copy_to(values.data()) << synchronize();
        for (uint i = 0u; i < count; ++i) {
            expect(values[i] == 6u * i + 21u) << i;
        }
    };

    "await_capture_only_spills_values_live_across_the_group"_test = [&] {
        constexpr uint count = 73u;
        for (uint mode = 0u; mode < 7u; ++mode) {
            const bool after = mode != 0u && mode != 5u;
            const bool needs_old = mode == 2u || mode == 3u || mode == 5u;
            Coroutine<void(Buffer<uint>)> task = [=](BufferUInt out) {
                UInt lane = dispatch_id().x;
                UInt result = 0u;
                $for (i, 0u, 3u) {
                    // The next loop resets this local before any use. A load
                    // inside the next activation cannot keep this one live.
                    result = 11u + i;
                    $await {
                        $async("peer") { $suspend("peer_step"); };
                        $async("writer") {
                            $suspend("before_set");
                            if (mode == 2u || mode == 5u) {
                                $if ((lane & 1u) != 0u) { result = lane + i; };
                            } else if (mode == 3u) {
                                result += lane;
                            } else if (mode == 4u) {
                                $if ((lane & 1u) != 0u) { result = lane + i; }
                                $else { result = i + 5u; };
                            } else {
                                result = lane + i;
                            }
                            $suspend("after_set");
                            if (mode != 2u) { out.atomic(lane).fetch_add(result); }
                        };
                    };
                    if (after) {
                        if (mode == 6u) {
                            $if ((lane & 1u) != 0u) { result = 1u; };
                        }
                        out.atomic(lane).fetch_add(result);
                    }
                };
            };
            const auto &graph = task.graph();
            expect(graph.spawn_edge_count() == 1u) << fatal;
            const auto &child = graph.spawn_edge(0u).jobs.front();
            expect(child.seed_mappings.size() == size_t(needs_old)) << mode;
            expect(graph.join_edge(0u).writeback_mappings.size() == size_t(after)) << mode;
            WavefrontCoroSchedulerConfig cfg;
            cfg.thread_count = 11u;
            cfg.child_frame_capacity = 3u;
            WavefrontCoroScheduler wave{device, task, cfg};
            auto out = device.create_buffer<uint>(count);
            luisa::vector<uint> values(count, 0u);
            stream << out.copy_from(values.data());
            stream << wave(out).dispatch(count);
            stream << out.copy_to(values.data()) << synchronize();
            for (uint lane = 0; lane < count; ++lane) {
                auto expected = 0u;
                for (uint i = 0; i < 3; ++i) {
                    auto value = lane + i;
                    if ((mode == 2u || mode == 5u) && !(lane & 1u)) { value = 11u + i; }
                    if (mode == 3u) { value += 11u; }
                    if (mode == 4u && !(lane & 1u)) { value = 5u + i; }
                    if (mode != 2u) { expected += value; }
                    if (after) { expected += mode == 6u && (lane & 1u) ? 1u : value; }
                }
                expect(values[lane] == expected) << mode << lane;
            }
        }
    };

    "await_single_task_preserves_the_storage_of_an_aliased_projection"_test = [&] {
        constexpr uint count = 47u;
        for (auto suspend : {false, true}) {
            Callable<void(uint2 &, uint &, uint &, uint)> update =
                [suspend](UInt2 &value, UInt &element, UInt &result, UInt lane) {
                    $await {
                        $async("update_projection") {
                            value = make_uint2(lane + 10u, lane + 20u);
                            if (suspend) { $suspend("read_projection"); }
                            result = element;
                        };
                    };
                };
            Coroutine<void(Buffer<uint>)> task = [&](BufferUInt output) {
                UInt lane = dispatch_x();
                UInt2 pair = make_uint2(lane + 1u, lane + 2u);
                UInt seen = 0u;
                update(pair, pair[lane & 1u], seen, lane);
                output.write(lane, pair.x + 128u * pair.y + 16384u * seen);
            };
            WavefrontCoroSchedulerConfig cfg;
            cfg.thread_count = 11u;
            cfg.child_frame_capacity = 3u;
            WavefrontCoroScheduler wave{device, task, cfg};
            auto out = device.create_buffer<uint>(count);
            luisa::vector<uint> values(count, 0u);
            stream << wave(out).dispatch(count);
            stream << out.copy_to(values.data()) << synchronize();
            for (uint i = 0u; i < count; ++i) {
                auto expected = (i + 10u) + 128u * (i + 20u) +
                                16384u * (i + ((i & 1u) ? 20u : 10u));
                expect(values[i] == expected) << i;
            }
        }
    };

    "await_shared_alloca_serializes_only_overlapping_components"_test = [&] {
        ScopedEnvVar verify{"LUISA_CORO_VERIFY_DENSE_DATAFLOW", "1"};
        constexpr uint count = 103u;
        Coroutine<void(Buffer<uint>)> shared =
            [](BufferUInt output) {
                UInt tid = dispatch_id().x;
                Float radiance = 10.0f;
                UInt independent = 0u;
                const Float before = radiance;
                $await {
                    $async("histogram") {
                        $suspend("gather_histogram");
                        independent = tid * 11u;
                    };
                    $async("direct") {
                        $suspend("direct_visible");
                        radiance += 2.0f;
                    };
                    $async("indirect") {
                        $suspend("light_visible");
                        $if((tid % 3u) != 0u) { radiance += 3.0f; };
                    };
                };
                $suspend("present");
                output.write(tid, independent + cast<uint>(radiance) * 2048u +
                                     cast<uint>(before) * 65536u);
            };
        const auto &graph = shared.graph();
        expect(graph.spawn_edges().size() == 1u) << fatal;
        const auto &site = graph.spawn_edges().front();
        expect(site.has_stolen_job && site.jobs.size() == 1u);
        expect(graph.frame_domain_count() == 2u);
        auto output = device.create_buffer<uint>(count);
        auto verify_output = [&](auto &scheduler) {
            luisa::vector<uint> data(count, ~0u);
            stream << output.copy_from(luisa::span{data});
            stream << scheduler(output).dispatch(count);
            stream << output.copy_to(luisa::span{data}) << synchronize();
            for (uint i = 0u; i < count; ++i) {
                const auto radiance = i % 3u == 0u ? 12u : 15u;
                expect(data[i] == i * 11u + radiance * 2048u + 10u * 65536u)
                    << "shared RMW or private snapshot changed in lane " << i;
            }
        };
        WavefrontCoroSchedulerConfig cfg;
        cfg.thread_count = 11u;
        cfg.child_frame_capacity = 2u;
        WavefrontCoroScheduler wave{device, shared, cfg};
        expect(wave.device_memory_usage() == wave.planned_device_memory_usage());
        verify_output(wave);
        StateMachineCoroScheduler machine{device, shared};
        verify_output(machine);
        PersistentThreadsCoroScheduler persistent{
            device, shared, PersistentThreadsCoroSchedulerConfig{.thread_count = 64u, .block_size = 64u}};
        verify_output(persistent);
    };

    "await_dynamic_indices_keep_disjoint_aggregate_prefixes"_test = [&] {
        constexpr uint count = 53u;
        for (auto alias : {false, true}) {
            Coroutine<void(Buffer<uint>)> arrays =
                [alias](BufferUInt output) {
                    UInt tid = dispatch_id().x;
                    Var<AsyncArrays> v;
                    for (auto i = 0u; i < 4u; i++) {
                        v.a[i] = tid + 10u + i;
                        v.b[i] = 100u + i;
                    }
                    UInt i = tid & 3u;
                    UInt j = (tid >> 1u) & 3u;
                    $await {
                        $async("a") {
                            $suspend("a_index");
                            v.a[i] += 2u;
                        };
                        $async("b") {
                            $suspend("b_index");
                            if (alias) {
                                v.a[j] += 3u;
                            } else {
                                v.b[j] += 3u;
                            }
                        };
                    };
                    UInt sum = 0u;
                    for (auto k = 0u; k < 4u; ++k) {
                        sum += v.a[k] * (k + 1u) + v.b[k] * (10u + k);
                    }
                    output.write(tid, sum);
                };
            const auto &graph = arrays.graph();
            expect(graph.spawn_edges().size() == (alias ? 0u : 1u)) << fatal;
            if (!alias) {
                const auto &edge = graph.spawn_edges().front();
                expect(edge.has_stolen_job && edge.jobs.size() == 1u) << fatal;
                expect(edge.jobs.front().seed_mappings.size() == 4u);
                expect(graph.join_edge(0u).writeback_mappings.size() == 4u);
            }
            WavefrontCoroSchedulerConfig cfg;
            cfg.thread_count = 11u;
            cfg.child_frame_capacity = 3u;
            WavefrontCoroScheduler wave{device, arrays, cfg};
            auto output = device.create_buffer<uint>(count);
            luisa::vector<uint> data(count, ~0u);
            stream << output.copy_from(luisa::span{data});
            stream << wave(output).dispatch(count);
            stream << output.copy_to(luisa::span{data}) << synchronize();
            for (auto t = 0u; t < count; t++) {
                uint expected = 0u;
                for (auto k = 0u; k < 4u; k++) {
                    auto a = t + 10u + k + ((t & 3u) == k ? 2u : 0u);
                    auto b = 100u + k;
                    if (((t >> 1u) & 3u) == k) { (alias ? a : b) += 3u; }
                    expected += a * (k + 1u) + b * (10u + k);
                }
                expect(data[t] == expected) << "dynamic index mutated another lane " << t;
            }
        }
    };

    "await_nested_shared_updates_once_per_dynamic_group"_test = [&] {
        constexpr uint count = 57u;
        Coroutine<void(Buffer<uint>)> nested = [](BufferUInt output) {
            UInt tid = dispatch_id().x;
            UInt value = 10u;
            $for(step, 3u) {
                $await {
                    $async("nested") {
                        $await {
                            $async("inner_left") {
                                $suspend("inner_value");
                                value += 2u;
                            };
                            $async("inner_right") { value += 3u; };
                        };
                    };
                    $async("outer") {
                        $suspend("outer_value");
                        value += tid + step;
                    };
                };
            };
            output.write(tid, value);
        };
        auto output = device.create_buffer<uint>(count);
        luisa::vector<uint> data(count, ~0u);
        WavefrontCoroSchedulerConfig cfg;
        cfg.thread_count = 13u;
        cfg.child_frame_capacity = 2u;
        WavefrontCoroScheduler wave{device, nested, cfg};
        stream << output.copy_from(luisa::span{data});
        stream << wave(output).dispatch(count);
        stream << output.copy_to(luisa::span{data}) << synchronize();
        for (auto t = 0u; t < count; t++) {
            expect(data[t] == 28u + 3u * t);
        }
    };

    "await_callable_and_plain_updates_alias_the_same_parent"_test = [&] {
        constexpr uint count = 97u;
        for (bool suspends : {false, true}) {
            Callable<void(uint &, uint)> add = [suspends](UInt &operand, UInt increment) {
                if (suspends) { $suspend("before_update"); }
                operand += increment;
            };
            Coroutine<void(Buffer<uint>)> transfer = [&](BufferUInt out) {
                UInt lane = dispatch_id().x;
                UInt2 pair = make_uint2(lane + 10u, 100u);
                const UInt snapshot = pair.x;
                UInt observed = 0u;
                $await {
                    $async("left") { add(pair.x, 2u); };
                    $async("right") { add(pair.x, 3u); };
                    $async("observe") { observed = pair.x; };
                    $async("independent") { pair.y += snapshot; };
                };
                out.write(3u * lane, pair.x);
                out.write(3u * lane + 1u, pair.y);
                out.write(3u * lane + 2u, observed);
            };
            auto buffer = device.create_buffer<uint>(3u * count);
            auto run = [&](auto &scheduler) {
                luisa::vector<uint> values(3u * count, ~0u);
                stream << buffer.copy_from(values.data());
                stream << scheduler(buffer).dispatch(count);
                stream << buffer.copy_to(values.data()) << synchronize();
                for (uint t = 0u; t < count; ++t) {
                    expect(values[3u * t] == t + 15u);
                    expect(values[3u * t + 1u] == t + 110u);
                    auto r = values[3u * t + 2u] - (t + 10u);
                    // No sibling order is part of the contract.
                    expect(r == 0u || r == 2u || r == 3u || r == 5u);
                }
            };
            StateMachineCoroScheduler serial{device, transfer};
            run(serial);
            WavefrontCoroScheduler wave{
                device, transfer,
                WavefrontCoroSchedulerConfig{.thread_count = 17u, .child_frame_capacity = 3u}};
            run(wave);
        }
    };

    "reference_projections_bind_to_the_original_lvalue"_test = [&] {
        Kernel1D record = [](BufferUInt out) {
            auto scope = luisa::compute::detail::FunctionBuilder::current()->current_scope();
            UInt3 v = make_uint3(1u, 2u, 3u);
            Var<AsyncArrays> arrays;
            using luisa::compute::detail::Ref;
            const Ref<luisa::uint3> &components = v;
            const Ref<AsyncArrays> &fields = arrays;
            const auto before = scope->statements().size();
            auto alias = components;
            auto view = fields;
            // Copying a reference must not load a possibly uninitialized
            // destination. Array-to-vector assignment (e.g. Ray::origin)
            // also takes a Ref by value.
            expect(scope->statements().size() == before);
            UInt3 saved = v;
            alias.x = 8u;
            view.a[1u] = v.x;
            out.write(0u, saved.x * 100u + v.x * 10u + arrays.a[1u]);
        };
        auto shader = device.compile(record);
        auto out = device.create_buffer<uint>(1u);
        uint observed = ~0u;
        stream << shader(out).dispatch(1u) << out.copy_to(&observed) << synchronize();
        expect(observed == 188u);
    };

    "await_all_conflicts_lower_suspending_calls_in_parent"_test = [&] {
        constexpr uint count = 37u;
        Callable<void(uint &, uint)> increment = [](UInt &v, UInt n) {
            $suspend("shared_increment");
            v += n;
        };
        Coroutine<void(Buffer<uint>)> both = [&](BufferUInt result) {
            UInt tid = dispatch_id().x;
            UInt total = 10u;
            $await {
                $async("a") { increment(total, 2u); };
                $async("b") { increment(total, tid + 3u); };
            };
            result.write(tid, total);
        };
        expect(both.graph().spawn_edges().empty());
        expect(both.graph().node_by_name("shared_increment") != nullptr);
        auto out = device.create_buffer<uint>(count);
        luisa::vector<uint> values(count, ~0u);
        WavefrontCoroScheduler wave{device, both, WavefrontCoroSchedulerConfig{.thread_count = 7u}};
        stream << out.copy_from(values.data());
        stream << wave(out).dispatch(count);
        stream << out.copy_to(values.data()) << synchronize();
        for (auto t = 0u; t < count; ++t) { expect(values[t] == 15u + t); }
    };

    "await_reuses_only_immutable_dispatch_arguments"_test = [&] {
        constexpr uint count = 53u;
        const AsyncArrays inputs{{20u, 5u, 7u, 1u}, {11u, 13u, 17u, 19u}};
        for (bool mutate : {false, true}) {
            Callable<uint(AsyncArrays)> sum = [](Var<AsyncArrays> parameters) {
                UInt result = 0u;
                for (uint i = 0u; i < 4u; ++i) {
                    result += parameters.a[i] + parameters.b[i];
                }
                return result;
            };
            Coroutine<void(Buffer<uint>, AsyncArrays)> task =
                [&](BufferUInt output, Var<AsyncArrays> parameters) {
                    UInt tid = dispatch_id().x;
                    UInt extra = 0u;
                    UInt result = 0u;
                    if (mutate) { parameters.a[tid % 4u] += tid; }
                    $suspend("classify");
                    $await {
                        $async("local") { extra = tid * 3u; };
                        $async("uniform") {
                            $suspend("consume");
                            result = sum(parameters);
                        };
                    };
                    output.write(tid, result + extra);
                };
            const auto &g = task.graph();
            expect(g.spawn_edges().size() == 1u) << fatal;
            const auto &e = g.spawn_edges().front();
            expect(e.has_stolen_job && e.jobs.size() == 1u) << fatal;
            const auto &input = e.jobs.front().shared_read_mappings;
            // A dynamic write to a[] keeps its four values live. No lane
            // overwrites b[], so the child can recover it from the argument.
            expect(input.size() == (mutate ? 4u : 0u)) << input.size();
            auto out = device.create_buffer<uint>(count);
            auto check = [&](auto &scheduler) {
                luisa::vector<uint> h(count, ~0u);
                stream << out.copy_from(h.data());
                stream << scheduler(out, inputs).dispatch(count);
                stream << out.copy_to(h.data()) << synchronize();
                for (uint t = 0u; t < count; ++t) {
                    expect(h[t] == 93u + t * (mutate ? 4u : 3u)) << t;
                }
            };
            WavefrontCoroScheduler wave{
                device, task,
                WavefrontCoroSchedulerConfig{.thread_count = 17u, .child_frame_capacity = 3u}};
            expect(wave.device_memory_usage() == wave.planned_device_memory_usage());
            check(wave);
            StateMachineCoroScheduler serial{device, task};
            check(serial);
        }
    };

    "await_replays_dispatch_values_in_suspended_callables"_test = [&] {
        static constexpr uint count = 53u;
        auto exercise = [&]<typename Parameters>(Parameters inputs, bool mutate) {
            Callable<float(Parameters)> read = [](Var<Parameters> p) {
                return p.offset.x + cast<float>(p.limit);
            };
            Coroutine<void(Buffer<float>, Parameters)> task =
                [&](BufferFloat output, Var<Parameters> p) {
                    UInt lane = dispatch_x();
                    Float extra = 0.0f;
                    Float result = 0.0f;
                    if (mutate) { p.offset.x += cast<float>(lane); }
                    $suspend("classify");
                    Callable<float(uint)> consume = [&](UInt id) {
                        $suspend("consume");
                        Float v = 0.0f;
                        $if (id < p.limit) {
                            v = read(p);
                            $suspend("transform");
                            if constexpr (std::is_same_v<Parameters, AsyncTransform>) {
                                v += p.transform[0][0] + p.inverse[1][1];
                            } else {
                                v += p.transform + p.inverse;
                            }
                        };
                        return v;
                    };
                    UInt turn = 0u;
                    $while (turn < 2u) {
                        $await {
                            $async("local") { extra = cast<float>(lane); };
                            $async("uniform") { result += consume(lane); };
                        };
                        turn += 1u;
                    };
                    output.write(lane, result + extra);
                };
            const auto &graph = task.graph();
            expect(graph.spawn_edges().size() == 1u) << fatal;
            const auto &edge = graph.spawn_edges().front();
            expect(edge.jobs.size() == 1u) << fatal;
            const auto &job = edge.jobs.front();
            const auto &desc = graph.frame_domain(job.child_domain_id).frame_desc;
            expect(job.shared_read_mappings.size() == (mutate ? 4u : 0u));
            for (auto name : {"consume", "transform"}) {
                const auto *node = graph.node_by_name(name, job.child_domain_id);
                expect(node != nullptr) << fatal;
                for (auto field : node->input_fields) {
                    expect(!desc.frame_field_type(field)->is_matrix()) << name << field;
                }
            }
            auto out = device.create_buffer<float>(count);
            auto check = [&](auto &scheduler) {
                luisa::vector<float> host(count, -1.0f);
                stream << out.copy_from(host.data());
                stream << scheduler(out, inputs).dispatch(count);
                stream << out.copy_to(host.data()) << synchronize();
                for (uint t = 0u; t < count; ++t) {
                    auto id = static_cast<float>(t);
                    auto value = t < inputs.limit ? 43.5f + (mutate ? id : 0.0f) : 0.0f;
                    expect(host[t] == 2.0f * value + id) << t;
                }
            };
            WavefrontCoroScheduler wave{
                device, task,
                WavefrontCoroSchedulerConfig{.thread_count = 17u, .child_frame_capacity = 3u}};
            expect(wave.device_memory_usage() == wave.planned_device_memory_usage());
            check(wave);
            StateMachineCoroScheduler serial{device, task};
            check(serial);

            return continuation_layout(task);
        };
        for (bool mutate : {false, true}) {
            auto small = exercise(AsyncScalars{2.0f, 0.5f, make_float4(4.0f), 37u}, mutate);
            auto wide = exercise(AsyncTransform{make_float4x4(2.0f), make_float4x4(0.5f),
                                                make_float4(4.0f), 37u}, mutate);
            expect(small == wide) << "Uniform matrix width must not change per-path storage or I/O";
        }
    };

    "shared_suspended_call_preserves_the_live_loop_state"_test = [&] {
        // The calls return to different sites. Neither branch payload can be
        // inherited by the loop head, even if it is live across the call.
        Callable<uint(uint)> query = [](UInt x) {
            $suspend("query");
            return x * 3u + 1u;
        };
        Coroutine<void(Buffer<uint>, uint)> walk = [&](BufferUInt data, UInt count) {
            UInt id = dispatch_x();
            $if ((id & 1u) == 0u) {
                data.write(id, query(id));
            };
            UInt bound = count + 2u;
            UInt step = 0u;
            $while (step < bound) {
                $suspend("walk");
                $if (((id ^ step) & 1u) == 0u) {
                    UInt first = data.read(id);
                    UInt v = query(step);
                    data.write(id, first + v);
                }
                $else {
                    UInt second = data.read(id);
                    UInt v = query(id + step);
                    data.write(id, second ^ v);
                };
                step += 1u;
            };
        };
        auto *entry = walk.graph().node_by_name("walk");
        expect(entry != nullptr) << fatal;
        size_t payload = 0u;
        for (auto index : entry->input_fields) {
            if (index >= CoroFrameDesc::reserved_field_count) {
                payload += walk.frame_desc().frame_field_type(index)->size();
            }
        }
        // Only the mutable loop counter needs to cross this cut.
        expect(payload <= sizeof(uint)) << payload;
        constexpr uint lanes = 53u;
        constexpr uint count = 4u;
        luisa::vector<uint> values(lanes, 7u);
        auto data = device.create_buffer<uint>(lanes);
        WavefrontCoroScheduler scheduler{
            device, walk, WavefrontCoroSchedulerConfig{.thread_count = 17u}};
        stream << data.copy_from(values.data());
        stream << scheduler(data, count).dispatch(lanes);
        stream << data.copy_to(values.data()) << synchronize();
        for (uint id = 0u; id < lanes; ++id) {
            uint value = (id & 1u) == 0u ? id * 3u + 1u : 7u;
            for (uint step = 0u; step < count + 2u; ++step) {
                if (((id ^ step) & 1u) == 0u) {
                    value += step * 3u + 1u;
                } else {
                    value ^= (id + step) * 3u + 1u;
                }
            }
            expect(values[id] == value) << id;
        }
    };

    "await_replays_read_only_references_through_a_suspending_caller"_test = [&] {
        // Before lowering the outer call the reader sees reference arguments,
        // not the distinct allocations at the actual call site.
        auto exercise = [&]<typename Parameters>(Parameters parameters) {
            Callable<void(Parameters &, float &)> read = [](Var<Parameters> &p, Float &v) {
                v += p.offset.x + cast<float>(p.limit);
                if constexpr (std::is_same_v<Parameters, AsyncTransform>) {
                    v += p.transform[0][0] + p.inverse[1][1];
                } else {
                    v += p.transform + p.inverse;
                }
            };
            Callable<void(Parameters &, float &)> apply = [&](Var<Parameters> &p, Float &v) {
                $suspend("read_parameters");
                read(p, v);
            };
            Coroutine<void(Buffer<float>, Parameters)> task =
                [&](BufferFloat out, Var<Parameters> p) {
                    UInt lane = dispatch_x();
                    Float v = cast<float>(lane);
                    Float weight = 0.0f;
                    $await {
                        $async("weight") {
                            $suspend("secondary");
                            weight = cast<float>(lane % 3u);
                        };
                        $async("lookup") { apply(p, v); };
                    };
                    out.write(lane, weight + v);
                };
            constexpr uint count = 53u;
            auto out = device.create_buffer<float>(count);
            auto check = [&](auto &scheduler) {
                luisa::vector<float> actual(count, -1.0f);
                stream << out.copy_from(actual.data());
                stream << scheduler(out, parameters).dispatch(count);
                stream << out.copy_to(actual.data()) << synchronize();
                for (uint i = 0u; i < count; ++i) {
                    expect(actual[i] == 43.5f + static_cast<float>(i + i % 3u)) << i;
                }
            };
            WavefrontCoroScheduler wave{
                device, task,
                WavefrontCoroSchedulerConfig{.thread_count = 17u, .child_frame_capacity = 3u}};
            check(wave);
            StateMachineCoroScheduler serial{device, task};
            check(serial);
            return continuation_layout(task);
        };
        auto narrow = exercise(AsyncScalars{2.0f, 0.5f, make_float4(4.0f), 37u});
        auto wide = exercise(AsyncTransform{make_float4x4(2.0f), make_float4x4(0.5f),
                                            make_float4(4.0f), 37u});
        expect(narrow == wide) << "A nested reader must not spill unchanged uniform fields";
    };

    "a_nested_reader_must_observe_writes_to_an_aliased_argument"_test = [&] {
        Callable<void(uint &, uint &)> update = [](UInt &source, UInt &destination) {
            destination += 3u;
            destination += source;
        };
        Callable<void(uint &, uint &)> apply = [&](UInt &source, UInt &destination) {
            $suspend("apply");
            update(source, destination);
        };
        Coroutine<void(Buffer<uint>)> task = [&](BufferUInt out) {
            UInt lane = dispatch_x();
            UInt value = lane + 1u;
            apply(value, value);
            out.write(lane, value);
        };
        constexpr uint count = 47u;
        auto out = device.create_buffer<uint>(count);
        WavefrontCoroScheduler wave{
            device, task, WavefrontCoroSchedulerConfig{.thread_count = 11u}};
        luisa::vector<uint> actual(count, 0u);
        stream << wave(out).dispatch(count);
        stream << out.copy_to(actual.data()) << synchronize();
        for (uint lane = 0u; lane < count; ++lane) {
            expect(actual[lane] == 2u * (lane + 4u)) << lane;
        }
    };

    "two_call_sites_replay_the_same_dispatch_fields"_test = [&] {
        constexpr uint count = 53u;
        auto exercise = [&]<typename Parameters>(Parameters inputs) {
            Callable<float(Parameters)> read = [](Var<Parameters> p) {
                if constexpr (std::is_same_v<Parameters, AsyncTransform>) {
                    return p.transform[0][0] + p.inverse[1][1] + p.offset.x;
                } else {
                    return p.transform + p.inverse + p.offset.x;
                }
            };
            Coroutine<void(Buffer<float>, Parameters)> task =
                [&](BufferFloat output, Var<Parameters> p) {
                    UInt lane = dispatch_x();
                    Float result = 0.0f;
                    p.offset.x += cast<float>(lane);
                    Callable<void(uint, float &)> walk = [&](UInt id, Float &value) {
                        UInt turn = 0u;
                        $while (turn < 2u) {
                            $suspend("trace");
                            $if (id < p.limit) { value += read(p); };
                            turn += 1u;
                        };
                    };
                    $if (lane % 2u == 0u) {
                        walk(lane + 2u, result);
                    } $else {
                        walk(lane, result);
                    };
                    output.write(lane, result);
                };
            auto &graph = task.graph();
            expect(graph.node_by_name("trace", 0u) != nullptr) << fatal;
            auto out = device.create_buffer<float>(count);
            auto check = [&](auto &scheduler) {
                luisa::vector<float> host(count, -1.0f);
                stream << out.copy_from(host.data());
                stream << scheduler(out, inputs).dispatch(count);
                stream << out.copy_to(host.data()) << synchronize();
                for (uint lane = 0u; lane < count; ++lane) {
                    auto id = lane + (lane % 2u == 0u ? 2u : 0u);
                    auto value = id < inputs.limit ? 2.0f * (6.5f + static_cast<float>(lane)) : 0.0f;
                    expect(host[lane] == value) << lane;
                }
            };
            WavefrontCoroScheduler wave{
                device, task, WavefrontCoroSchedulerConfig{.thread_count = 17u}};
            StateMachineCoroScheduler serial{device, task};
            check(wave);
            check(serial);
            return continuation_layout(task);
        };
        auto scalars = exercise(AsyncScalars{2.0f, 0.5f, make_float4(4.0f), 37u});
        auto matrices = exercise(AsyncTransform{make_float4x4(2.0f), make_float4x4(0.5f),
                                                make_float4(4.0f), 37u});
        expect(scalars == matrices) << "Call sites must share the dispatch source across suspends";
    };

    "wide_shared_inputs_stay_in_the_ready_prefix"_test = [&] {
        constexpr uint count = 79u;
        for (auto both_suspend : {false, true}) {
            auto program = [both_suspend] {
                Callable<uint(uint)> through = [both_suspend](UInt v) {
                    if (both_suspend) { $suspend("inside_first"); }
                    return v + 5u;
                };
                return Coroutine<void(Buffer<uint>)>{[&](BufferUInt out) {
                    UInt lane = dispatch_id().x;
                    Local<uint> table{73u};
                    for (uint k = 0u; k < 73u; ++k) {
                        table[k] = (lane + 2u) * (k + 3u);
                    }
                    UInt a = 0u;
                    UInt b = 0u;
                    $await {
                        $async("ready") {
                            a = through(table[lane % 73u]);
                            out.atomic(lane).fetch_add(1u);
                        };
                        $async("delayed") {
                            b = table[(lane + 11u) % 73u];
                            $if((lane & 1u) != 0u) {
                                $suspend("inside_second");
                                b += 13u;
                            };
                            out.atomic(lane).fetch_add(2u);
                        };
                    };
                    out.atomic(lane).fetch_add(a + b);
                }};
            };
            // Exercise both compilation orders, including cache hits.
            for (bool separate : {false, true, true, false}) {
                ScopedEnvVar mode{"LUISA_CORO_DISABLE_TASK_FUSION", separate ? "1" : "0"};
                auto task = program();
                const auto &graph = task.graph();
                const bool split = separate || both_suspend;
                expect(split ? graph.frame_domain_count() == 2u : graph.frame_domain_count() <= 1u);
                expect(graph.spawn_edge_count() == (split ? 1u : 0u));
                expect(!graph.nodes_by_name("inside_second").empty());
                auto output = device.create_buffer<uint>(count);
                luisa::vector<uint> data(count, 0u);
                WavefrontCoroScheduler wave{
                    device, task,
                    WavefrontCoroSchedulerConfig{.thread_count = 13u, .child_frame_capacity = 3u}};
                expect(wave.device_memory_usage() == wave.planned_device_memory_usage());
                stream << output.copy_from(data.data());
                stream << wave(output).dispatch(count);
                stream << output.copy_to(data.data()) << synchronize();
                for (uint i = 0u; i < count; ++i) {
                    const uint a = (i + 2u) * (i % 73u + 3u) + 5u;
                    const uint b = (i + 2u) * ((i + 11u) % 73u + 3u) + (i & 1u) * 13u;
                    expect(data[i] == a + b + 3u);
                }
            }
        }
    };


    "await_wide_last_task_has_no_sibling_to_overlap"_test = [&] {
        using Packet = std::array<uint, 40u>;
        constexpr auto count = 29u;
        auto input = device.create_buffer<Packet>(count);
        auto output = device.create_buffer<uint>(count);
        luisa::vector<Packet> packets(count);
        for (uint i = 0u; i < count; ++i) {
            for (uint j = 0u; j < 40u; ++j) { packets[i][j] = i * 43u + j; }
        }
        stream << input.copy_from(packets.data()) << synchronize();
        for (auto width : {8u, 36u}) {
            for (bool separate : {true, false, false}) {
                ScopedEnvVar mode{"LUISA_CORO_DISABLE_TASK_FUSION", separate ? "1" : "0"};
                Coroutine<void(Buffer<Packet>, Buffer<uint>)> task =
                    [width](BufferVar<Packet> source, BufferUInt out) {
                        UInt lane = dispatch_id().x;
                        auto values = source.read(lane);
                        UInt first = 0u;
                        UInt second = 0u;
                        $await {
                            $async_inline("commit") { first = 5u * lane; };
                            $async("consume") {
                                for (uint k = 0u; k < width; ++k) { second += values[k]; }
                                $suspend("probe_after_reduce");
                                out.atomic(lane).fetch_add(7u);
                            };
                        };
                        out.write(lane, first + second + out.read(lane));
                    };
                const auto &graph = task.graph();
                const auto split = separate || width < 32u;
                expect(graph.spawn_edge_count() == (split ? 1u : 0u));
                expect(!graph.nodes_by_name("probe_after_reduce").empty());
                WavefrontCoroScheduler wave{
                    device, task,
                    WavefrontCoroSchedulerConfig{.thread_count = 7u, .child_frame_capacity = 2u}};
                expect(wave.device_memory_usage() == wave.planned_device_memory_usage());
                luisa::vector<uint> data(count, 0u);
                stream << output.copy_from(data.data());
                stream << wave(input, output).dispatch(count);
                stream << output.copy_to(data.data()) << synchronize();
                for (uint i = 0u; i < count; ++i) {
                    const uint sum = width * i * 43u + (width - 1u) * width / 2u;
                    expect(data[i] == sum + 5u * i + 7u);
                }
            }
        }
    };

    "await_prices_live_mutable_inputs_after_an_inline_prefix"_test = [&] {
        using Packet = std::array<uint, 36u>;
        constexpr uint lanes = 23u;
        auto input = device.create_buffer<Packet>(lanes);
        auto output = device.create_buffer<uint>(lanes);
        luisa::vector<Packet> packets(lanes);
        for (uint i = 0u; i < lanes; ++i) {
            for (uint k = 0u; k < 36u; ++k) { packets[i][k] = i * 73u + k + 1u; }
        }
        stream << input.copy_from(packets.data()) << synchronize();
        for (uint live : {8u, 36u}) {
            for (bool separate : {true, false, false}) {
                ScopedEnvVar mode{"LUISA_CORO_DISABLE_TASK_FUSION", separate ? "1" : "0"};
                Coroutine<void(Buffer<Packet>, Buffer<uint>)> worker =
                    [live](BufferVar<Packet> source, BufferUInt out) {
                        UInt lane = dispatch_x();
                        auto values = source.read(lane);
                        UInt first = 0u;
                        UInt sum = 0u;
                        $await {
                            $async_inline("commit") { first = 3u * lane; };
                            $async("update") {
                                for (uint k = 0u; k < 36u; ++k) {
                                    if (k < live) {
                                        values[k] += lane;
                                    } else {
                                        values[k] = lane;
                                    }
                                }
                                $suspend("after_update");
                                for (uint k = 0u; k < 36u; ++k) { sum += values[k]; }
                                out.atomic(lane).fetch_add(5u);
                            };
                        };
                        out.write(lane, first + sum + out.read(lane));
                    };
                const auto &graph = worker.graph();
                expect(graph.spawn_edge_count() == size_t(separate || live == 8u)) << live << separate;
                expect(!graph.nodes_by_name("after_update").empty());
                WavefrontCoroScheduler wave{
                    device, worker,
                    WavefrontCoroSchedulerConfig{.thread_count = 7u, .child_frame_capacity = 2u}};
                expect(wave.device_memory_usage() == wave.planned_device_memory_usage());
                luisa::vector<uint> data(lanes, 0u);
                stream << output.copy_from(data.data());
                stream << wave(input, output).dispatch(lanes);
                stream << output.copy_to(data.data()) << synchronize();
                for (uint i = 0u; i < lanes; ++i) {
                    const uint sum = live * i * 73u + live * (live + 1u) / 2u;
                    expect(data[i] == sum + 39u * i + 5u) << i << live << separate;
                }
            }
        }
    };

    "await_uses_shared_projections_to_estimate_fusion"_test = [&] {
        using Packet = std::array<uint, 72u>;
        constexpr uint count = 13u;
        ScopedEnvVar mode{"LUISA_CORO_DISABLE_TASK_FUSION", "0"};
        for (uint overlap : {0u, 1u, 2u}) {
            Coroutine<void(Buffer<Packet>, Buffer<uint>)> parts =
                [overlap](BufferVar<Packet> input, BufferUInt out) {
                    UInt tid = dispatch_id().x;
                    auto values = input.read(tid);
                    UInt a = 0u;
                    UInt b = 0u;
                    $await {
                        $async("left") {
                            for (uint k = 0u; k < 36u; ++k) { a += values[k]; }
                        };
                        $async("right") {
                            $suspend("before_projection");
                            if (overlap == 2u) {
                                b = values[(tid * 5u) % 72u];
                            } else {
                                const uint base = overlap == 1u ? 0u : 36u;
                                for (uint k = 0u; k < 36u; ++k) { b += values[k + base]; }
                            }
                        };
                    };
                    out.write(tid, a + b);
                };
            const auto &graph = parts.graph();
            expect(graph.spawn_edge_count() == size_t(overlap != 1u)) << overlap;
            auto input = device.create_buffer<Packet>(count);
            auto output = device.create_buffer<uint>(count);
            luisa::vector<Packet> packets(count);
            luisa::vector<uint> data(count, 0u);
            for (uint i = 0u; i < count; ++i) {
                for (uint k = 0u; k < 72u; ++k) { packets[i][k] = i * 73u + k + 1u; }
            }
            WavefrontCoroScheduler wave{
                device, parts,
                WavefrontCoroSchedulerConfig{.thread_count = 7u, .child_frame_capacity = 2u}};
            stream << input.copy_from(packets.data());
            stream << wave(input, output).dispatch(count);
            stream << output.copy_to(data.data()) << synchronize();
            for (uint i = 0; i < count; ++i) {
                const uint a = 36u * i * 73u + 666u;
                const uint b = overlap == 2u ? packets[i][i * 5u % 72u] :
                               overlap == 1u ? a : a + 36u * 36u;
                expect(data[i] == a + b) << i << overlap;
            }
        }
    };

    "await_parked_task_mutates_a_private_copy_of_its_inputs"_test = [&] {
        constexpr uint lanes = 79u;
        luisa::vector<uint> initial(lanes), actual(lanes);
        for (uint i = 0; i < lanes; ++i) { initial[i] = 13u * i + 29u; }
        auto buffer = device.create_buffer<uint>(lanes);
        for (bool publish : {false, true}) {
            Coroutine<void(Buffer<uint>)> group = [publish](BufferUInt out) {
                UInt id = dispatch_x();
                UInt state = out.read(id);
                $await {
                    $async("worker") {
                        $if ((id & 1u) == 0u) {
                            state += id + 17u;
                            $suspend("after_change");
                        };
                        $suspend("consume");
                        if (!publish) { out.write(id, state); }
                    };
                };
                if (publish) { out.write(id, state); }
            };
            auto &graph = group.graph();
            expect(graph.spawn_edge_count() == 1u) << fatal;
            auto &site = graph.spawn_edge(0u);
            expect(!site.has_stolen_job && site.jobs.size() == 1u) << fatal;
            auto &child = site.jobs.front();
            expect(child.seed_mappings.size() == size_t(publish));
            expect(graph.join_edge(0u).writeback_mappings.size() == size_t(publish));
            if (!publish) { expect(!child.shared_read_mappings.empty()); }
            for (bool soa : {true, false}) {
                WavefrontCoroSchedulerConfig config;
                config.thread_count = 11u;
                config.child_frame_capacity = 3u;
                config.global_memory_soa = soa;
                config.frame_buffer_compaction = true;
                WavefrontCoroScheduler wave{device, group, config};
                expect(wave.device_memory_usage() == wave.planned_device_memory_usage());
                auto &layout = wave.domain_frame_layout(child.child_domain_id);
                if (soa) {
                    for (auto &m : child.shared_read_mappings) {
                        expect(layout.is_field_omitted(m.child_field_index));
                    }
                }
                stream << buffer.copy_from(initial.data());
                stream << wave(buffer).dispatch(lanes);
                stream << buffer.copy_to(actual.data()) << synchronize();
                for (uint i = 0; i < lanes; ++i) {
                    expect(actual[i] == initial[i] + ((i & 1u) == 0u ? i + 17u : 0u)) << i << publish << soa;
                }
            }
        }
    };

    "await_parked_sites_reuse_inputs_only_after_their_own_join"_test = [&] {
        constexpr uint count = 83u;
        constexpr uint sites = 4u;
        Coroutine<void(Buffer<uint>)> compute = [](BufferUInt out) {
            UInt id = dispatch_id().x;
            UInt total = out.read(id);
            // This child can still be reading its parent's inputs when the
            // adopted task reaches any of the four inner await sites.
            UInt borrowed = out.read(id) + 23u;
            UInt check = 0u;
            $await {
                $async_inline("owner") {
                    $suspend("begin");
                    $for (round, 0u, 3u) {
                        for (uint i = 0u; i < sites; ++i) {
                            $if (((id + round + i) & 1u) == 0u) {
                                UInt scale = total * 3u + i + 7u;
                                UInt offset = total + i + round;
                                $await {
                                    $async("update") {
                                        $suspend("update.pause");
                                        total += scale ^ offset;
                                    };
                                };
                            };
                        }
                    };
                };
                $async("observer") {
                    $suspend("observer.pause");
                    check = borrowed;
                };
            };
            out.write(id, total + check);
        };
        auto &graph = compute.graph();
        expect(graph.spawn_edge_count() == sites + 1u) << fatal;
        luisa::vector<size_t> reference, live;
        for (auto &site : graph.spawn_edges()) {
            expect(site.parent_domain_id == 0u && site.jobs.size() == 1u) << fatal;
            auto &child = site.jobs.front();
            expect(!child.shared_read_mappings.empty()) << fatal;
            if (site.has_stolen_job) {
                expect(live.empty());
                for (auto &x : child.shared_read_mappings) { live.emplace_back(x.parent_field_index); }
                continue;
            }
            expect(!child.seed_mappings.empty()) << fatal;
            luisa::vector<size_t> inputs;
            for (auto &x : child.shared_read_mappings) { inputs.emplace_back(x.parent_field_index); }
            for (auto &x : child.seed_mappings) { inputs.emplace_back(x.parent_field_index); }
            std::sort(inputs.begin(), inputs.end());
            expect(std::adjacent_find(inputs.begin(), inputs.end()) == inputs.end());
            if (reference.empty()) { reference = inputs; }
            expect(inputs == reference);
        }
        expect(!live.empty() && !reference.empty()) << fatal;
        for (auto slot : live) {
            expect(std::find(reference.begin(), reference.end(), slot) == reference.end());
        }
        WavefrontCoroScheduler wave{
            device, compute,
            WavefrontCoroSchedulerConfig{.thread_count = 17u, .child_frame_capacity = 3u}};
        expect(wave.device_memory_usage() == wave.planned_device_memory_usage());
        auto out = device.create_buffer<uint>(count);
        luisa::vector<uint> data(count);
        for (uint i = 0; i < count; ++i) { data[i] = 31u + i; }
        stream << out.copy_from(data.data());
        stream << wave(out).dispatch(count);
        stream << out.copy_to(data.data()) << synchronize();
        for (uint lane = 0; lane < count; ++lane) {
            auto total = 31u + lane;
            for (uint round = 0; round < 3u; ++round) {
                for (uint i = 0; i < sites; ++i) {
                    if ((lane + round + i) & 1u) { continue; }
                    total += (total * 3u + i + 7u) ^ (total + i + round);
                }
            }
            expect(data[lane] == total + 54u + lane) << lane;
        }
    };

    "await_admission_shares_readonly_leaves_with_the_parent_task"_test = [&] {
        constexpr uint count = 79u;
        constexpr uint width = 19u;
        Coroutine<void(Buffer<uint>)> together = [](BufferUInt out) {
            UInt lane = dispatch_id().x;
            Local<uint> table{19u};
            for (uint i = 0u; i < 19u; ++i) {
                table[i] = (lane + 1u) * (i + 7u);
            }
            UInt first = 0u;
            UInt second = 0u;
            $await {
                $async("lookup_first") {
                    first = table[lane % 19u];
                    $suspend("after_read");
                };
                $async("lookup_second") {
                    $suspend("before_read");
                    second = table[(lane + 3u) % 19u];
                };
            };
            out.write(lane, first + second);
        };
        auto &graph = together.graph();
        expect(graph.spawn_edges().size() == 1u) << fatal;
        auto &site = graph.spawn_edges().front();
        expect(site.has_stolen_job && site.jobs.size() == 1u) << fatal;
        const auto &reads = site.jobs.front().shared_read_mappings;
        const auto &parent = graph.node(*site.stolen_entry_node_index);
        const auto *admit = graph.edge(site.from_node_index, *site.stolen_entry_node_index);
        expect(admit != nullptr) << fatal;
        expect(reads.size() >= width);
        for (const auto &m : reads) {
            auto &fields = parent.input_fields;
            expect(std::find(fields.begin(), fields.end(), m.parent_field_index) != fields.end());
        }
        // One shared table, not a second copy live across the same edge.
        expect(admit->store_fields.size() < 2u * width);
        auto out = device.create_buffer<uint>(count);
        luisa::vector<uint> h(count, ~0u);
        WavefrontCoroScheduler wave{
            device, together,
            WavefrontCoroSchedulerConfig{.thread_count = 13u, .child_frame_capacity = 2u}};
        expect(wave.device_memory_usage() == wave.planned_device_memory_usage());
        stream << out.copy_from(h.data());
        stream << wave(out).dispatch(count);
        stream << out.copy_to(h.data()) << synchronize();
        for (uint t = 0u; t < count; ++t) {
            expect(h[t] == (t + 1u) * (t % width + (t + 3u) % width + 14u));
        }
    };

    "await_and_suspend_use_the_same_replay_budget"_test = [&] {
        constexpr uint count = 61u;
        for (uint mode = 0u; mode < 4u; ++mode) {
            for (bool parallel : {false, true}) {
                Coroutine<void(Buffer<uint>, Buffer<uint>, AsyncArrays)> compute =
                    [mode, parallel](BufferUInt input, BufferUInt output, Var<AsyncArrays> p) {
                        UInt tid = dispatch_id().x;
                        auto prepare = [&]() -> UInt {
                            switch (mode) {
                                case 0u: return p.b[0u] + 7u;
                                case 1u: return ((p.b[0u] ^ 13u) + p.b[1u]) * p.b[2u];
                                case 2u: return input.read(tid);
                                default: return p.a[0u];
                            }
                        };
                        UInt saved = prepare();
                        if (mode == 2u) { input.write(tid, 0x123456u); }
                        $suspend("prepared");
                        auto work = [&] {
                            $suspend("use_value");
                            if (mode != 3u) {
                                output.write(tid, saved);
                            } else {
                                // Eliminate a captured read with no live user.
                                UInt unused = saved + 4u;
                                static_cast<void>(unused);
                                output.write(tid, 42u);
                            }
                        };
                        if (parallel) {
                            $await {
                                $async("first") { $suspend("independent"); };
                                $async("replay") { work(); };
                            };
                        } else {
                            work();
                        }
                    };
                const auto &graph = compute.graph();
                const auto *use = graph.node_by_name("use_value");
                expect(use != nullptr) << fatal;
                size_t spill_count = 0u;
                for (auto field : use->input_fields) {
                    if (field >= CoroFrameDesc::reserved_field_count) { ++spill_count; }
                }
                const auto expected_spills = size_t(mode == 1u || mode == 2u);
                if (parallel) {
                    expect(graph.spawn_edges().size() == 1u) << fatal;
                    const auto &job = graph.spawn_edge(0u).jobs.front();
                    const auto retained = job.shared_read_mappings.size();
                    expect(retained == expected_spills) << mode;
                    const auto &domain = graph.frame_domain(job.child_domain_id);
                    expect(domain.parent_slot_field.has_value()) << fatal;
                    const auto &fields = use->input_fields;
                    expect(std::find(fields.begin(), fields.end(), *domain.parent_slot_field) != fields.end());
                }
                // Child suspension retains its parent link in addition to
                // exactly the same user values as an ordinary suspension.
                expect(spill_count == expected_spills + size_t(parallel)) << mode;
                auto x = device.create_buffer<uint>(count);
                auto y = device.create_buffer<uint>(count);
                const AsyncArrays p{{5u, 12u, 3u, 4u}, {11u, 13u, 17u, 19u}};
                luisa::vector<uint> input(count);
                luisa::vector<uint> result(count, ~0u);
                for (uint t = 0u; t < count; ++t) { input[t] = t * 7u + 31u; }
                WavefrontCoroScheduler wave{
                    device, compute,
                    WavefrontCoroSchedulerConfig{.thread_count = 17u, .child_frame_capacity = 2u}};
                stream << x.copy_from(input.data()) << y.copy_from(result.data());
                stream << wave(x, y, p).dispatch(count);
                stream << y.copy_to(result.data()) << x.copy_to(input.data()) << synchronize();
                for (uint t = 0u; t < count; ++t) {
                    uint expected[] = {18u, ((11u ^ 13u) + 13u) * 17u, t * 7u + 31u, 42u};
                    expect(result[t] == expected[mode]) << mode << t;
                    if (mode == 2u) { expect(input[t] == 0x123456u); }
                }
            }
        }
    };

    "await_preserves_a_snapshot_but_reads_the_worker_at_the_use_site"_test = [&] {
        ScopedEnvVar no_cache{"LUISA_CORO_COMPILE_CACHE", "0"};
        for (bool snapshot : {false, true}) {
            Coroutine<void(Buffer<uint>)> compute = [snapshot](BufferUInt out) {
                UInt tid = dispatch_id().x;
                UInt saved = warp_lane_id();
                $await {
                    $async("first") {
                        $suspend("resume_first");
                        out.write(tid * 2u, warp_lane_id());
                    };
                    $async("second") {
                        $suspend("resume_second");
                        UInt current = warp_lane_id();
                        if (snapshot) { current += saved * 128u; }
                        out.write(tid * 2u + 1u, current);
                    };
                };
            };
            const auto &graph = compute.graph();
            const auto *first = graph.node_by_name("resume_first");
            const auto *second = graph.node_by_name("resume_second");
            expect(first != nullptr && second != nullptr) << fatal;
            expect(graph.spawn_edge_count() == 1u) << fatal;
            const auto &job = graph.spawn_edge(0u).jobs.front();
            expect(job.shared_read_mappings.size() == size_t(snapshot));
            expect(continuation_reads_lane(compute[first->index].function()));
            expect(continuation_reads_lane(compute[second->index].function()));
        }
    };

    "coroutines_check_workgroup_requirements_in_nested_callables"_test = [&] {
        Callable<void()> barrier = [] { sync_block(); };
        Callable<void()> subgroup = [] { sync_subgroup(); };
        Callable<uint(uint)> quad = [](UInt v) { return quad_swap_x(v); };
        Callable<void()> nested = [&] { barrier(); };
        Callable<void()> split = [] {
            split_barrier_arrive();
            split_barrier_wait();
        };
        Callable<uint()> shared = [] {
            Shared<uint> values{64u};
            values[thread_id().x] = 7u;
            return values[thread_id().x];
        };
        Callable<uint(uint)> active = [](UInt v) {
            return warp_active_sum(v) + warp_lane_id();
        };
        using luisa::compute::detail::coro_workgroup_violation;
        expect(coro_workgroup_violation(barrier.function()) != nullptr);
        expect(coro_workgroup_violation(subgroup.function()) != nullptr);
        expect(coro_workgroup_violation(quad.function()) != nullptr);
        expect(coro_workgroup_violation(nested.function()) != nullptr);
        expect(coro_workgroup_violation(split.function()) != nullptr);
        expect(coro_workgroup_violation(shared.function()) != nullptr);
        expect(coro_workgroup_violation(active.function()) == nullptr);
    };

    "suspending_callables_observe_builtins_at_their_use_site"_test = [&] {
        enum Case : uint {
            direct, wrapped, explicit_argument, local_copy, async_wrap,
            parent_copy, conditional, child_copy, parent_read, two_copies
        };
        for (uint mode = direct; mode <= two_copies; ++mode) {
            Callable<uint(uint)> suspended = [mode](UInt explicit_lane) {
                UInt saved = warp_lane_id();
                $suspend("read_builtin");
                if (mode == explicit_argument) { return explicit_lane; }
                if (mode == local_copy) { return saved; }
                return UInt{warp_lane_id()};
            };
            Callable<uint(uint)> wrap = [&](UInt lane) { return suspended(lane); };
            Coroutine<void(Buffer<uint>)> compute = [&](BufferUInt out) {
                UInt i = dispatch_id().x;
                UInt lane = warp_lane_id();
                UInt value = 0u;
                if (mode == async_wrap) {
                    $await {
                        $async("first") { $suspend("sibling"); };
                        $async("second") { value = wrap(lane); };
                    };
                } else if (mode == parent_copy) {
                    $suspend("read_builtin");
                    value = lane;
                } else if (mode == conditional) {
                    $suspend("intermediate");
                    $if ((i & 1u) != 0u) { lane = warp_lane_id(); };
                    $suspend("read_builtin");
                    value = lane;
                } else if (mode == child_copy) {
                    $await {
                        $async("first") { $suspend("sibling"); };
                        $async("second") {
                            UInt local = warp_lane_id();
                            $suspend("read_builtin");
                            value = local;
                        };
                    };
                } else if (mode == parent_read) {
                    $suspend("read_builtin");
                    value = warp_lane_id();
                } else if (mode == two_copies) {
                    $suspend("intermediate");
                    UInt other = warp_lane_id();
                    $suspend("read_builtin");
                    value = lane ^ (other << 8u);
                } else if (mode == direct) {
                    value = suspended(lane);
                } else {
                    value = wrap(lane);
                }
                out.write(i, value);
            };
            const auto &graph = compute.graph();
            const auto *use = graph.node_by_name("read_builtin");
            expect(use != nullptr) << fatal;
            auto reads_live = mode == direct || mode == wrapped ||
                              mode == async_wrap || mode == parent_read;
            expect(continuation_reads_lane(compute[use->index].function()) == reads_live) << mode;
            size_t spills = 0u;
            for (auto field : use->input_fields) {
                if (field >= CoroFrameDesc::reserved_field_count) { ++spills; }
            }
            // A single call site returns to a fixed block. The root can
            // reconstruct the output index from coro_id.x. Only a child
            // needs a separate link to its parent across this suspension.
            const auto &inputs = use->input_fields;
            const bool child = mode == async_wrap || mode == child_copy;
            expect((use->domain_id != 0u) == child) << fatal;
            if (child) {
                const auto &domain = graph.frame_domain(use->domain_id);
                expect(domain.parent_slot_field.has_value()) << fatal;
                expect(std::find(inputs.begin(), inputs.end(), *domain.parent_slot_field) != inputs.end()) << mode;
            } else {
                expect(std::find(inputs.begin(), inputs.end(), 0u) != inputs.end()) << mode;
            }
            auto snapshots = reads_live ? 0u : mode == two_copies ? 2u : 1u;
            expect(spills == size_t{child} + snapshots) << mode;
            if (mode == conditional || mode == two_copies) {
                const auto *middle = graph.node_by_name("intermediate");
                expect(middle != nullptr) << fatal;
                expect(continuation_reads_lane(compute[middle->index].function())) << mode;
            }
        }
    };

    "persistent_join_retains_launch_identity_used_only_by_grandchildren"_test = [&] {
        constexpr uint width = 19u, height = 7u, depth = 3u;
        constexpr uint count = width * height * depth;
        Coroutine<void(Buffer<uint>)> compute = [](BufferUInt output) {
            $suspend("before_await");
            $await {
                $async("root_side") { $suspend("root_pause"); };
                $async("nested") {
                    $await {
                        $async("nested_side") { $suspend("nested_pause"); };
                        $async("writer") {
                            $suspend("writer_pause");
                            auto id = dispatch_id();
                            auto size = dispatch_size();
                            UInt i = id.x + size.x * (id.y + size.y * id.z);
                            output.atomic(i).fetch_add(size.z + 1u);
                        };
                    };
                };
            };
        };
        const auto &graph = compute.graph();
        expect(graph.spawn_edge_count() == 2u) << fatal;
        auto out = device.create_buffer<uint>(count);
        for (bool global : {false, true}) {
            PersistentThreadsCoroScheduler pt{device, compute,
                PersistentThreadsCoroSchedulerConfig{
                    .thread_count = 128u, .block_size = 64u, .global_memory_frames = global}};
            for (const auto &site : graph.spawn_edges()) {
                if (site.parent_domain_id != 0u) { continue; }
                auto &inputs = pt.frame_io_plan().input_fields[site.after_spawn_node_index];
                for (size_t field = 0; field + 1u < CoroFrameDesc::reserved_field_count; ++field) {
                    expect(std::find(inputs.begin(), inputs.end(), field) != inputs.end());
                }
            }
            luisa::vector<uint> data(count, 0u);
            stream << out.copy_from(luisa::span{data});
            stream << pt(out).dispatch(make_uint3(width, height, depth));
            stream << out.copy_to(luisa::span{data}) << synchronize();
            for (auto actual : data) { expect(actual == depth + 1u); }
        }
    };
}
