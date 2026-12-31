// Structured $await/$async lowering, multi-domain CoroGraph, .lcc cache,
// and StateMachine vs PersistentThreads parity tests.
#include "ut/ut.hpp"
#include "coro_test_utils.h"
#include "coro_test_env.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <string>

#include <luisa/luisa-compute.h>
#include <luisa/ast/callable_library.h>
#include <luisa/core/platform.h>
#include <luisa/core/stl/filesystem.h>
#include <luisa/coro/schedulers/persistent_threads.h>
#include <luisa/coro/schedulers/state_machine.h>
#include <luisa/coro/schedulers/wavefront.h>
#include <luisa/coro/schedulers/graph_wavefront.h>
#include <luisa/dsl/coro_func.h>
#include <luisa/dsl/sugar.h>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::coro;
using namespace boost::ut;
using namespace boost::ut::literals;

struct SpawnPair {
    float a;
    uint b;
};
LUISA_STRUCT(SpawnPair, a, b) {};

namespace {

using luisa::test::coro_test::ScopedEnvVar;

class ScopedTempDir {
    luisa::filesystem::path _path;

public:
    explicit ScopedTempDir(luisa::string_view suffix) {
        std::error_code ec;
        auto base = luisa::filesystem::temp_directory_path(ec);
        auto ticks = static_cast<unsigned long long>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        _path = base / luisa::platform::path_from_narrow(
                           luisa::format("luisa_{}_{}", suffix, ticks));
        luisa::filesystem::create_directories(_path, ec);
    }

    ~ScopedTempDir() {
        std::error_code ec;
        luisa::filesystem::remove_all(_path, ec);
    }

    [[nodiscard]] luisa::string narrow() const {
        return luisa::platform::path_to_narrow(_path);
    }
    [[nodiscard]] const luisa::filesystem::path &path() const noexcept { return _path; }
};

[[nodiscard]] const Statement *find_first_stmt(const ScopeStmt *scope, Statement::Tag tag) noexcept {
    if (scope == nullptr) { return nullptr; }
    for (const Statement *s : scope->statements()) {
        if (s == nullptr) { continue; }
        if (s->tag() == tag) { return s; }
        if (s->tag() == Statement::Tag::IF) {
            auto *ifs = static_cast<const IfStmt *>(s);
            if (auto *r = find_first_stmt(ifs->true_branch(), tag)) { return r; }
            if (auto *r = find_first_stmt(ifs->false_branch(), tag)) { return r; }
        } else if (s->tag() == Statement::Tag::LOOP) {
            if (auto *r = find_first_stmt(static_cast<const LoopStmt *>(s)->body(), tag)) { return r; }
        } else if (s->tag() == Statement::Tag::FOR) {
            if (auto *r = find_first_stmt(static_cast<const ForStmt *>(s)->body(), tag)) { return r; }
        }
    }
    return nullptr;
}

}// namespace

void test_await_lvalues(Device &device, Stream &stream);
void test_join_pressure(Device &device, Stream &stream);

int main(int argc, char *argv[]) {
    auto options = luisa::test::coro_test::parse_options(argc, argv);
    auto dc = luisa::test::coro_test::create_device(options);
    auto &device = dc.device;
    auto stream = device.create_stream();
    test_await_lvalues(device, stream);
    test_join_pressure(device, stream);

    "spawn_ast_and_callable_library_roundtrip"_test = [] {
        ScopedEnvVar disable_cache{"LUISA_CORO_COMPILE_CACHE", "0"};
        Coroutine<void(Buffer<uint>)> c = [](BufferUInt out) {
            UInt tid = dispatch_id().x;
            UInt x = tid + 1u;
            dsl::await_() % [&] {
                $async_inline("worker_0") {
                    $if (x > 10u) { $break; };
                    out.write(tid, x * 2u);
                };
                for (uint i = 0u; i < 3u; ++i) {
                    $async(luisa::format("unroll_{}", i)) {
                        $if (i == 2u) { $break; };
                        out.atomic(tid).fetch_add(i + 1u);
                    };
                }
            };
        };
        expect(c.function().may_spawn());
        expect(find_first_stmt(c.function_builder()->body(), Statement::Tag::SPAWN) != nullptr);

        CallableLibrary lib;
        lib.add_callable("spawn_coro", c.function_builder());
        auto bytes = lib.serialize();
        expect(!bytes.empty());

        CallableLibrary loaded;
        loaded.load(bytes);
        auto fb = loaded.get_function_builder("spawn_coro");
        expect(fb != nullptr) << fatal;
        expect(fb->function().may_spawn());
        auto *sp = find_first_stmt(fb->body(), Statement::Tag::SPAWN);
        expect(sp != nullptr) << fatal;
        auto *spawn_stmt = static_cast<const SpawnStmt *>(sp);
        expect(spawn_stmt->job_count() == 4u) << fatal;
        expect(spawn_stmt->jobs()[0]->inline_task);
        expect(!spawn_stmt->jobs()[1]->inline_task);
        expect(spawn_stmt->job_name(0u) == "worker_0");
        expect(spawn_stmt->job_name(1u) == "unroll_0");
        expect(spawn_stmt->job_name(2u) == "unroll_1");
        expect(spawn_stmt->job_name(3u) == "unroll_2");
    };

    "spawn_graph_join_steal_widening_partial_and_nested"_test = [] {
        ScopedEnvVar disable_cache{"LUISA_CORO_COMPILE_CACHE", "0"};

        // Buffer-only work still joins. The parent also keeps four scalar loads live.
        Coroutine<void(Buffer<uint>, Buffer<uint>)> side_effect_coro =
            [](BufferUInt parent_only_buf, BufferUInt side_effect_out) {
                UInt base = dispatch_id().x;
                UInt p0 = parent_only_buf.read(base * 4u + 0u);
                UInt p1 = parent_only_buf.read(base * 4u + 1u);
                UInt p2 = parent_only_buf.read(base * 4u + 2u);
                UInt p3 = parent_only_buf.read(base * 4u + 3u);
                $suspend("before_side_effect");
                UInt local_seed = base + 3u;
                dsl::await_() % [&] {
                    $async("side_effect") {
                        $suspend("inner_side_effect");
                        side_effect_out.write(base, local_seed + 99u);
                    };
                };
                parent_only_buf.write(base, p0 + p1 + p2 + p3);
            };
        {
            const auto &g = side_effect_coro.graph();
            expect(g.spawn_edge_count() == 1u) << fatal;
            const auto &se = g.spawn_edge(0u);
            expect(!se.has_stolen_job);
            expect(se.jobs.size() == 1u) << fatal;
            expect(se.jobs[0].name == "side_effect");
            expect(g.frame_domain_count() == 2u) << fatal;
            expect(g.frame_domain(0u).name == "root");
            expect(g.frame_domain(1u).name == "side_effect");
            expect(g.domain_by_name("side_effect") == &g.frame_domain(1u));
            expect(g.frame_domain(1u).parent_slot_field.has_value());
            expect(g.join_edge_count() == 1u) << fatal;
            expect(g.join_edges().front().writeback_mappings.empty());
            expect(g.frame_domain(1u).frame_desc.total_size() <
                   g.frame_domain(0u).frame_desc.total_size());
        }

        // 2. Non-sugar chained await_().async(...) + First-Job Continuation Stealing + bool widening + partial struct writebacks
        Coroutine<void(Buffer<uint>, Buffer<float>)> joined_coro =
            [](BufferUInt out_u, BufferFloat out_f) {
                UInt tid = dispatch_id().x;
                // A resource snapshot must survive admission, even when
                // inexpensive dispatch arithmetic can be replayed.
                UInt shared_val = out_u.read(tid) + 10u;
                Bool flag_a = false;
                Bool3 flag3 = make_bool3(false, false, false);
                Var<SpawnPair> pair;
                pair.a = 0.0f;
                pair.b = 0u;
                UInt out0 = 0u;
                dsl::await_()
                    .async("walk_cam", [&] {
                        out0 = shared_val * 2u;
                    })
                    .async("walk_light", [&] {
                        flag_a = (shared_val & 1u) == 0u;
                        flag3.x = true;
                        pair.a = cast<float>(shared_val) + 0.5f;
                    })
                    .async("connect", [&] {
                        flag3.z = (shared_val > 5u);
                        pair.b = shared_val + 77u;
                    });
                out_u.write(tid, out0 + ite(flag_a, 1u, 0u) +
                                     ite(flag3.x, 2u, 0u) + ite(flag3.z, 4u, 0u) + pair.b);
                out_f.write(tid, pair.a);
            };
        {
            const auto &g = joined_coro.graph();
            expect(g.spawn_edge_count() == 1u) << fatal;
            const auto &se = g.spawn_edge(0u);
            expect(se.has_stolen_job);
            expect(se.stolen_entry_node_index.has_value());
            expect(se.join_token.has_value());
            expect(g.node_by_name("walk_cam") != nullptr);
            expect(g.node_by_name("walk_light") != nullptr);
            expect(g.node_by_name("connect") != nullptr);
            expect(g.node_by_name("spawn0.join") != nullptr);
            expect(g.domain_by_name("walk_light") != nullptr);
            expect(g.domain_by_name("connect") != nullptr);
            // walk_cam stolen into root; walk_light and connect form 2 child domains.
            expect(se.jobs.size() == 2u) << fatal;
            expect(se.jobs[0].name == "walk_light");
            expect(se.jobs[1].name == "connect");
            expect(g.frame_domain_count() == 3u) << fatal;
            expect(g.join_edge_count() == 2u) << fatal;
            for (const auto &je : g.join_edges()) {
                for (const auto &m : je.writeback_mappings) {
                    expect(!m.bit_offset.has_value());
                    if (m.widened_bool) {
                        expect(m.carrier_type == Type::of<uint32_t>());
                    }
                }
            }
            for (const auto &jg : se.jobs) {
                expect(!jg.shared_read_mappings.empty());
            }
        }

        // 3. Nested $await (depth == 2) & same-name suspend across domains keeps domain 0 priority
        Coroutine<void(Buffer<uint>)> nested_coro = [](BufferUInt out) {
            UInt tid = dispatch_id().x;
            UInt base = tid * 4u;
            UInt s = 0u;
            $await {
                $async("outer_worker") {
                    $suspend("same_name");
                    UInt inner_acc = base;
                    $await {
                        for (uint k = 0u; k < 2u; ++k) {
                            $async(luisa::format("inner_k{}", k)) {
                                out.atomic(tid).fetch_add(inner_acc + k);
                            };
                        }
                    };
                    s = base + 1u;
                };
            };
            $suspend("same_name");
            out.atomic(tid).fetch_add(s);
        };
        {
            const auto &g = nested_coro.graph();
            bool has_depth2 = false;
            for (const auto &fd : g.frame_domains()) {
                if (fd.depth == 2u) { has_depth2 = true; }
            }
            expect(has_depth2);
            const auto *primary = g.node_by_name("same_name");
            expect(primary != nullptr) << fatal;
            expect(primary->domain_id == 0u);
            auto all_same = g.nodes_by_name("same_name");
            expect(all_same.size() == 2u);
        }
    };


    "await_joins_values_and_buffer_only_work"_test = [&] {
        Coroutine<void(Buffer<uint>, Buffer<uint>)> tasks = [](BufferUInt out, BufferUInt side) {
            UInt lane = dispatch_id().x;
            UInt left = 0u;
            UInt right = 0u;
            $await {
                $async("left") {
                    $suspend("left_step");
                    left = lane + 7u;
                };
                $async("right") {
                    $suspend("right_step");
                    right = lane * 3u;
                };
                $async("independent") {
                    $suspend("side_step");
                    side.write(lane, 5u * lane + 11u);
                };
            };
            // Both values are live across another suspension. Delaying a join
            // until the first read would change the graph at this point.
            $suspend("after_group");
            out.write(lane, left + right);
        };
        const auto &graph = tasks.graph();
        expect(graph.spawn_edge_count() == 1u) << fatal;
        const auto &edge = graph.spawn_edge(0u);
        expect(edge.has_stolen_job);
        expect(edge.jobs.size() == 2u) << fatal;
        expect(edge.jobs[0].name == "right");
        expect(edge.jobs[1].name == "independent");
        expect(graph.join_edge_count() == 2u) << fatal;
        for (const auto &join : graph.join_edges()) {
            const bool writes_parent = join.child_domain_id == edge.jobs[0].child_domain_id;
            expect(join.writeback_mappings.empty() == !writes_parent);
        }
        constexpr uint count = 53u;
        auto output = device.create_buffer<uint>(count);
        auto auxiliary = device.create_buffer<uint>(count);
        luisa::vector<uint> sums(count, ~0u), values(count, ~0u);
        WavefrontCoroSchedulerConfig config;
        config.thread_count = 11u;
        config.child_frame_capacity = 3u;
        WavefrontCoroScheduler scheduler{device, tasks, config};
        stream << output.copy_from(luisa::span{sums})
               << auxiliary.copy_from(luisa::span{values});
        stream << scheduler(output, auxiliary).dispatch(count);
        stream << output.copy_to(luisa::span{sums})
               << auxiliary.copy_to(luisa::span{values}) << synchronize();
        for (uint i = 0u; i < count; ++i) {
            expect(sums[i] == 4u * i + 7u) << "joined lane " << i;
            expect(values[i] == 5u * i + 11u) << "buffer-only lane " << i;
        }
    };


    "await_nested_side_effects_are_visible_through_another_view"_test = [&] {
        ScopedEnvVar verify_dataflow{"LUISA_CORO_VERIFY_DENSE_DATAFLOW", "1"};
        constexpr uint count = 53u;
        constexpr uint offset = 64u;
        Coroutine<void(Buffer<uint>, Buffer<uint>, Buffer<uint>, Buffer<uint>, Buffer<uint>)> tasks =
            [offset](BufferUInt writer, BufferUInt reader, BufferUInt observed,
                     BufferUInt inner, BufferUInt outer) {
                UInt lane = dispatch_id().x;
                $await {
                    $async("outer") {
                        $await {
                            $async("write") {
                                $suspend("before_write");
                                writer.atomic(lane).fetch_add(1u);
                                inner.atomic(lane).fetch_add(1u);
                            };
                        };
                        $suspend("after_write");
                        writer.atomic(lane).fetch_add(2u);
                        outer.atomic(lane).fetch_add(1u);
                    };
                };
                observed.write(lane, reader.read(lane + offset));
            };
        const auto &graph = tasks.graph();
        expect(graph.spawn_edge_count() == 2u) << fatal;
        expect(graph.join_edge_count() == 2u) << fatal;
        for (const auto &join : graph.join_edges()) {
            expect(join.writeback_mappings.empty());
        }
        auto data = device.create_buffer<uint>(offset + count);
        auto out = device.create_buffer<uint>(count);
        // Independent resources keep the two job counts distinguishable
        // even when a corrupt capture redirects every lane to index zero.
        auto inner = device.create_buffer<uint>(count);
        auto outer = device.create_buffer<uint>(count);
        auto verify = [&](auto &scheduler) {
            luisa::vector<uint> inner_count(count, 0u), outer_count(count, 0u);
            stream << inner.copy_from(inner_count.data()) << outer.copy_from(outer_count.data());
            luisa::vector<uint> host(offset + count, 0u), observed(count, ~0u);
            stream << data.copy_from(host.data()) << out.copy_from(observed.data());
            stream << scheduler(data.view(offset, count), data.view(), out, inner, outer).dispatch(count);
            stream << inner.copy_to(inner_count.data()) << outer.copy_to(outer_count.data());
            stream << out.copy_to(observed.data()) << data.copy_to(host.data()) << synchronize();
            for (uint i = 0u; i < offset; ++i) { expect(host[i] == 0u); }
            for (uint i = 0u; i < count; ++i) {
                expect(observed[i] == 3u) << "early parent resume in lane " << i;
                expect(host[i + offset] == 3u) << "incorrect side effect in lane " << i;
                expect(inner_count[i] == 1u) << "inner job count in lane " << i;
                expect(outer_count[i] == 1u) << "outer job count in lane " << i;
            }
        };
        WavefrontCoroScheduler wf{
            device, tasks, WavefrontCoroSchedulerConfig{
                               .thread_count = 11u,
                               .execution_block_size = 64u,
                               .child_frame_capacity = 2u}};
        verify(wf);
        StateMachineCoroScheduler sm{device, tasks};
        verify(sm);
        PersistentThreadsCoroScheduler pt{
            device, tasks, PersistentThreadsCoroSchedulerConfig{.thread_count = 64u, .block_size = 64u}};
        verify(pt);
    };

    "await_reenters_callable_with_independent_sibling_activations"_test = [&] {
        Callable<uint(uint)> step = [](UInt x) {
            UInt before = x * 3u;
            $suspend("inside_step");
            return before + 2u;
        };
        Callable<void(uint &, uint &)> update = [&](UInt &left, UInt &right) {
            $await {
                $async("advance_left") { left = step(left); };
                $async("advance_right") { right = step(right + 1u); };
            };
        };
        Coroutine<void(Buffer<uint>)> task = [&](BufferUInt out) {
            const UInt i = dispatch_x();
            UInt a = i;
            UInt b = 2u * i + 1u;
            $for (iteration, 0u, 3u) {
                update(a, b);
                // Observe both results before the next dynamic group starts.
                out.write(3u * i + iteration, a * 65537u + b);
            };
        };
        constexpr uint count = 37u;
        const auto &graph = task.graph();
        expect(graph.spawn_edge_count() == 1u) << fatal;
        auto out = device.create_buffer<uint>(3u * count);
        auto check = [&](auto &scheduler) {
            luisa::vector<uint> values(3u * count, ~0u);
            stream << out.copy_from(values.data());
            stream << scheduler(out).dispatch(count);
            stream << out.copy_to(values.data()) << synchronize();
            for (uint i = 0u; i < count; ++i) {
                uint a = i, b = 2u * i + 1u;
                for (uint j = 0u; j < 3u; ++j) {
                    a = a * 3u + 2u;
                    b = (b + 1u) * 3u + 2u;
                    expect(values[3u * i + j] == a * 65537u + b) << i << j;
                }
            }
        };
        WavefrontCoroScheduler wf{
            device, task, WavefrontCoroSchedulerConfig{
                              .thread_count = 7u,
                              .execution_block_size = 64u,
                              .child_frame_capacity = 1u}};
        check(wf);
        StateMachineCoroScheduler sm{device, task};
        check(sm);
        PersistentThreadsCoroScheduler pt{
            device, task, PersistentThreadsCoroSchedulerConfig{.thread_count = 64u, .block_size = 64u}};
        check(pt);
    };

    "spawn_reserves_ids_assigned_by_shared_callable_lowering"_test = [&] {
        ScopedEnvVar disable_cache{"LUISA_CORO_COMPILE_CACHE", "0"};
        // The input module contains token 1 in two helpers. When lowered
        // into the same root they need tokens 1 and 2. The spawn allocator
        // cannot reuse 2 even though it was absent in the input module.
        Callable<uint(uint)> first = [](UInt x) {
            $suspend(1u, "first");
            return x + 3u;
        };
        Callable<uint(uint)> second = [](UInt x) {
            $suspend(1u, "second");
            return 2u * x;
        };
        Coroutine<void(Buffer<uint>)> task = [&](BufferUInt out) {
            const UInt i = dispatch_x();
            const UInt from_helper = second(first(i));
            UInt child = 0u;
            $await {
                $async("use_result") {
                    $suspend(17u, "child");
                    child = from_helper + 5u;
                };
            };
            out.write(i, child + from_helper);
        };
        const auto &graph = task.graph();
        expect(graph.spawn_edge_count() == 1u);
        expect(graph.node_by_name("first") != nullptr);
        expect(graph.node_by_name("second") != nullptr);
        expect(graph.node_by_name("child") != nullptr);
        constexpr uint count = 37u;
        auto output = device.create_buffer<uint>(count);
        luisa::vector<uint> values(count, 0xdeadbeefu);
        WavefrontCoroSchedulerConfig config;
        config.thread_count = 13u;
        config.child_frame_capacity = 3u;
        WavefrontCoroScheduler scheduler{device, task, config};
        stream << output.copy_from(luisa::span{values});
        stream << scheduler(output).dispatch(count);
        stream << output.copy_to(luisa::span{values}) << synchronize();
        for (uint i = 0u; i < count; ++i) {
            expect(values[i] == (i + 3u) * 4u + 5u) << "lane " << i;
        }
    };

    "await_takeover_call_tokens_cannot_alias_uncompiled_children"_test = [&] {
        ScopedTempDir dir{"takeover_tokens"};
        auto path = dir.narrow();
        ScopedEnvVar enable{"LUISA_CORO_COMPILE_CACHE", "1"};
        ScopedEnvVar cache_dir{"LUISA_CORO_COMPILE_CACHE_DIR", path.c_str()};
        // Each function owns tokens 1 and 2. Lowering the parent-taken
        // task expands this to four continuations after allocating the
        // second task's entry and exit, before compiling its domain.
        auto record = [] {
            Callable<uint(uint)> first = [](UInt x) {
                $suspend(1u, "first.a");
                UInt y = x + 3u;
                $suspend(2u, "first.b");
                return y * 2u;
            };
            Callable<uint(uint)> second = [](UInt x) {
                $suspend(1u, "second.a");
                UInt y = x + 7u;
                $suspend(2u, "second.b");
                return y * 3u;
            };
            return Coroutine<void(Buffer<uint>)>{[&](BufferUInt out) {
                const UInt i = dispatch_x();
                UInt left = 0u, right = 0u;
                $await {
                    $async("left_path") { left = second(first(i)); };
                    $async("right_path") { right = first(i + 1u); };
                };
                out.write(i, left + right);
            }};
        };
        for (uint run = 0u; run < 2u; run++) {
            auto task = record();
            const auto &graph = task.graph();
            expect(graph.spawn_edge_count() == 1u);
            expect(graph.frame_domain_count() == 2u);
            expect(graph.spawn_edges().front().has_stolen_job);
            expect(graph.node_by_name("right_path", 1u) != nullptr);
            expect(graph.node_by_name("first.a", 0u) != nullptr);
            expect(graph.node_by_name("first.a", 1u) != nullptr);
            expect(graph.node_by_name("second.b", 0u) != nullptr);
            constexpr uint count = 37u;
            auto output = device.create_buffer<uint>(count);
            luisa::vector<uint> values(count, 0xdeadbeefu);
            WavefrontCoroSchedulerConfig config;
            config.thread_count = 13u;
            config.child_frame_capacity = 3u;
            WavefrontCoroScheduler scheduler{device, task, config};
            stream << output.copy_from(luisa::span{values});
            stream << scheduler(output).dispatch(count);
            stream << output.copy_to(luisa::span{values}) << synchronize();
            for (uint i = 0u; i < count; ++i) {
                expect(values[i] == ((i + 3u) * 2u + 7u) * 3u + (i + 4u) * 2u) << "lane " << i;
            }
        }
    };

    "queue_hints_follow_boundary_exports_through_calls_and_cache"_test = [&] {
        ScopedTempDir dir{"boundary_hints"};
        auto path = dir.narrow();
        ScopedEnvVar enable{"LUISA_CORO_COMPILE_CACHE", "1"};
        ScopedEnvVar cache_dir{"LUISA_CORO_COMPILE_CACHE_DIR", path.c_str()};

        auto record = [](bool siblings) {
            Callable<uint(uint)> helper = [](UInt x) {
                Expr<uint> hint = (x * 3u) & 7u;
                $suspend("nested_key", coro_frame_export("second_value", hint),
                         coro_frame_export("coro_hint", hint));
                return x + hint;
            };
            return Coroutine<void(Buffer<uint>)>{[&](BufferUInt out) {
                UInt i = dispatch_x();
                UInt key = (7u - i) & 7u;
                $suspend("root_key", coro_frame_export("coro_hint", key));
                UInt v = helper(i);
                // Both keys can be physically live here. Neither was exported
                // at this suspension, and a debug label must not authorize it.
                UInt debug = v + 2u;
                debug.set_name("coro_hint");
                $suspend("no_key");
                UInt extra = 0u;
                if (siblings) {
                    $await {
                        $async("use_debug") { extra = debug; };
                        $async("use_key") {
                            $suspend("after_fork");
                            out.write(i, key + v);
                        };
                    };
                } else {
                    extra = debug;
                    out.write(i, key + v);
                }
                out.write(i, out.read(i) + extra);
            }};
        };
        constexpr uint n = 73u;
        auto out = device.create_buffer<uint>(n);
        auto verify = [&](auto &scheduler) {
            std::array<uint, n> got{};
            stream << out.copy_from(got.data());
            stream << scheduler(out).dispatch(n);
            stream << out.copy_to(got.data()) << synchronize();
            for (uint i = 0u; i < n; ++i) {
                auto v = i + ((i * 3u) & 7u);
                expect(got[i] == ((7u - i) & 7u) + 2u * v + 2u) << i;
            }
        };
        for (auto siblings : {false, true}) {
            for (uint round = 0u; round < 2u; ++round) {
                auto task = record(siblings);
                auto &g = task.graph();
                auto index = [&](auto name) {
                    auto *node = g.node_by_name(name, 0u);
                    expect(node != nullptr) << fatal;
                    return node->index;
                };
                auto outer = index("root_key");
                auto inner = index("nested_key");
                auto plain = index("no_key");
                auto a = g.exported_field(outer, "coro_hint", Type::of<uint>());
                auto b = g.exported_field(inner, "coro_hint", Type::of<uint>());
                expect(a.has_value() && b.has_value()) << fatal;
                expect(*a != *b);
                expect(b == g.exported_field(inner, "second_value", Type::of<uint>()));
                expect(!g.exported_field(inner, "coro_hint", Type::of<float>()).has_value());
                expect(!g.exported_field(plain, "coro_hint", Type::of<uint>()).has_value());
                WavefrontCoroSchedulerConfig cfg;
                cfg.thread_count = 37u;
                cfg.child_frame_capacity = 3u;
                cfg.hint_range = 8u;
                cfg.hint_fields = {"root_key", "nested_key", "no_key", "nested_key"};
                cfg.report_stats = true;
                cfg.global_memory_soa = true;
                using Wave = WavefrontCoroScheduler<Buffer<uint>>;
                auto quote = Wave::quote_device_memory(device, task, cfg);
                Wave wave{device, task, cfg};
                expect(wave.config().hint_fields.size() == 2u);
                expect(quote == wave.planned_device_memory_usage());
                verify(wave);
                expect(quote == wave.device_memory_usage());
                auto &&stats = wave.last_dispatch_stats().continuations;
                expect(stats[outer].hint_sort_count > 0u);
                expect(stats[inner].hint_sort_count > 0u);
                expect(stats[plain].hint_sort_count == 0u);
                if (siblings) { continue; }
                using Graph = GraphWavefrontCoroScheduler<Buffer<uint>>;
                GraphWavefrontCoroSchedulerConfig policy;
                policy.thread_count = cfg.thread_count;
                policy.hint_fields = cfg.hint_fields;
                policy.hint_range = cfg.hint_range;
                policy.tail_megakernel_threshold = 0u;
                policy.selective_scheduling = true;
                policy.counter_readback_batch_size = 1u;
                policy.counter_readback_pipeline_depth = 1u;
                auto graph_quote = Graph::quote_device_memory(device, task, policy);
                Graph graph{device, task, policy};
                expect(graph.config().hint_fields.size() == 2u);
                verify(graph);
                expect(graph_quote == graph.device_memory_usage());
                auto &&counts = graph.last_dispatch_stats().continuation_hint_sort_count;
                expect(counts[outer] > 0u);
                expect(counts[inner] > 0u);
                expect(counts[plain] == 0u);
            }
        }
    };

    "queue_hints_check_all_root_sites_with_the_same_name"_test = [&] {
        ScopedTempDir dir{"repeated_hints"};
        auto path = dir.narrow();
        ScopedEnvVar enable{"LUISA_CORO_COMPILE_CACHE", "1"};
        ScopedEnvVar cache_dir{"LUISA_CORO_COMPILE_CACHE_DIR", path.c_str()};
        auto record = [] {
            Callable<uint(uint)> plain = [](UInt i) {
                $suspend("shade");
                return i + 1u;
            };
            Callable<uint(uint)> keyed = [](UInt v) {
                $suspend("shade", coro_frame_export("coro_hint", v & 7u));
                return v * 3u;
            };
            return Coroutine<void(Buffer<uint>)>{[&](BufferUInt out) {
                UInt i = dispatch_x();
                UInt a = plain(i);
                UInt b = keyed(a);
                $suspend("shade", coro_frame_export("coro_hint", (b + 2u) & 7u));
                UInt x = 0u, y = 0u;
                $await {
                    $async("first") { x = b + i; };
                    $async("child") {
                        $suspend("shade", coro_frame_export("coro_hint", i & 7u));
                        y = i + 5u;
                    };
                };
                out.write(i, x + y);
            }};
        };
        std::array<uint, 73u> result{};
        auto out = device.create_buffer<uint>(result.size());
        for (auto round = 0u; round < 2u; ++round) {
            auto task = record();
            auto &g = task.graph();
            WavefrontCoroSchedulerConfig cfg;
            cfg.thread_count = 23u;
            cfg.child_frame_capacity = 3u;
            cfg.hint_range = 8u;
            cfg.hint_fields = {"shade", "shade"};
            cfg.report_stats = true;
            using Wave = WavefrontCoroScheduler<Buffer<uint>>;
            auto quote = Wave::quote_device_memory(device, task, cfg);
            Wave wave{device, task, cfg};
            expect(quote == wave.planned_device_memory_usage());
            stream << wave(out).dispatch(static_cast<uint>(result.size()));
            stream << out.copy_to(result.data()) << synchronize();
            expect(quote == wave.device_memory_usage());
            auto &stats = wave.last_dispatch_stats().continuations;
            uint sorted = 0u, disabled = 0u, child = 0u;
            for (auto *node : g.nodes_by_name("shade")) {
                auto key = g.exported_field(node->index, "coro_hint", Type::of<uint>());
                if (node->domain_id != 0u) {
                    ++child;
                    expect(key.has_value());
                    expect(stats[node->index].hint_sort_count == 0u);
                } else if (key) {
                    ++sorted;
                    expect(stats[node->index].hint_sort_count != 0u)
                        << "unsorted same-name queue " << node->index;
                } else {
                    ++disabled;
                    expect(stats[node->index].hint_sort_count == 0u);
                }
            }
            expect(sorted == 2u && disabled == 1u && child == 1u);
            expect(wave.config().hint_fields.size() == 1u);
            for (uint i = 0u; i < result.size(); ++i) {
                expect(result[i] == (i + 1u) * 3u + i + i + 5u) << i;
            }
        }
    };

    "spawn_lcc_cold_and_warm_cache_roundtrip"_test = [&] {
        ScopedTempDir dir{"spawn_cache"};
        auto dir_str = dir.narrow();
        ScopedEnvVar cache_enable{"LUISA_CORO_COMPILE_CACHE", "1"};
        ScopedEnvVar cache_dir{"LUISA_CORO_COMPILE_CACHE_DIR", dir_str.c_str()};

        // Dense verification deliberately bypasses both cache reads and writes.
        // Exercise both modes independently, including under a diagnostic runner.
        auto make_cached_coro = [](bool dense) {
            ScopedEnvVar dataflow{"LUISA_CORO_VERIFY_DENSE_DATAFLOW", dense ? "1" : "0"};
            ScopedEnvVar reaching{"LUISA_CORO_VERIFY_DENSE_REACHING_VALUES", dense ? "1" : "0"};
            return Coroutine<void(Buffer<uint>, uint)>{[](BufferUInt out, UInt n) {
                UInt tid = dispatch_id().x;
                UInt s1 = 0u;
                UInt seed = tid + 7u;
                // Read the zeroed buffer before the child's atomics. This
                // value must be relocated and cannot be replayed.
                UInt shared = out.read(tid) + tid + 17u;
                $await {
                    $async("cached_s1") {
                        $suspend("child_step");
                        s1 = tid + 10u;
                    };
                    $async("cached_loop") {
                        $if((tid & 1u) != 0u) { seed += shared; };
                        $for (k, 0u, n) {
                            out.atomic(tid).fetch_add(k + 1u);
                        };
                    };
                };
                out.atomic(tid).fetch_add(s1 + seed);
            }};
        };

        constexpr uint N = 64u;
        auto out_buf = device.create_buffer<uint>(N);
        auto cold = make_cached_coro(false);
        size_t lcc_count = 0u;
        for (auto &entry : luisa::filesystem::directory_iterator(dir.path())) {
            if (entry.path().extension() == ".lcc") { ++lcc_count; }
        }
        expect(lcc_count >= 1u);

        auto warm = make_cached_coro(false);
        auto verified = make_cached_coro(true);
        expect(warm.graph().node_count() == cold.graph().node_count());
        expect(warm.graph().frame_domain_count() == cold.graph().frame_domain_count());
        expect(warm.graph().spawn_edge_count() == cold.graph().spawn_edge_count());
        expect(warm.graph().join_edge_count() == cold.graph().join_edge_count());
        for (size_t di = 0u; di < cold.graph().frame_domain_count(); ++di) {
            expect(warm.graph().frame_domain(di).name == cold.graph().frame_domain(di).name);
        }
        expect(warm.subroutine_count() == cold.subroutine_count());
        for (auto *graph : {&cold.graph(), &warm.graph(), &verified.graph()}) {
            expect(graph->spawn_edge_count() == 1u) << fatal;
            const auto &site = graph->spawn_edge(0u);
            expect(site.has_stolen_job && site.jobs.size() == 1u) << fatal;
            const auto &job = site.jobs.front();
            const auto &after = graph->node(site.after_spawn_node_index);
            const auto *admit = graph->edge(site.from_node_index, *site.stolen_entry_node_index);
            const auto *join = graph->edge(*site.join_wait_node_index, site.after_spawn_node_index);
            const auto *step = graph->node_by_name("child_step", 0u);
            expect(admit != nullptr && join != nullptr && step != nullptr) << fatal;
            auto has = [](const auto &fields, size_t field) noexcept {
                return std::find(fields.begin(), fields.end(), field) != fields.end();
            };
            // The child borrows one capture and seeds another. Neither
            // snapshot is reread or re-published by the stolen branch.
            expect(!job.shared_read_mappings.empty() && !job.seed_mappings.empty());
            auto check = [&](const auto &captures, bool borrowed) {
                for (const auto &mapping : captures) {
                    auto f = mapping.parent_field_index;
                    expect(has(admit->store_fields, f));
                    expect(!has(join->store_fields, f));
                    expect(!has(step->input_fields, f));
                    expect(has(step->relocation_fields, f) == borrowed);
                    expect(!has(after.input_fields, f));
                    expect(!has(after.relocation_fields, f));
                }
            };
            check(job.shared_read_mappings, true);
            check(job.seed_mappings, false);
            for (const auto &mapping : graph->join_edge(0u).writeback_mappings) {
                auto f = mapping.parent_field_index;
                expect(!has(admit->store_fields, f));
                expect(!has(join->store_fields, f));
                expect(has(step->relocation_fields, f));
                expect(has(after.input_fields, f));
            }
        }

        auto run_once = [&](const auto &coro, uint dynamic_n) {
            ScopedEnvVar verify_queues{"LUISA_CORO_WAVEFRONT_VERIFY_QUEUES", "1"};
            std::array<uint, N> host{};
            stream << out_buf.copy_from(host.data()) << synchronize();
            StateMachineCoroScheduler sm{device, coro};
            PersistentThreadsCoroScheduler pt{
                device, coro,
                PersistentThreadsCoroSchedulerConfig{.thread_count = N, .block_size = 64u}};
            WavefrontCoroScheduler wf{
                device, coro,
                WavefrontCoroSchedulerConfig{
                    .thread_count = N,
                    .execution_block_size = 64u,
                    .child_frame_capacity = 16u}};
            stream << sm(out_buf, dynamic_n).dispatch(N)
                   << out_buf.copy_to(host.data()) << synchronize();
            for (uint t = 0u; t < N; ++t) {
                uint expected = (t + 10u) + (t + 7u) + ((t & 1u) ? t + 17u : 0u) +
                                (dynamic_n * (dynamic_n + 1u)) / 2u;
                expect(host[t] == expected);
            }
            host.fill(0u);
            stream << out_buf.copy_from(host.data()) << synchronize();
            stream << pt(out_buf, dynamic_n).dispatch(N)
                   << out_buf.copy_to(host.data()) << synchronize();
            for (uint t = 0u; t < N; ++t) {
                uint expected = (t + 10u) + (t + 7u) + ((t & 1u) ? t + 17u : 0u) +
                                (dynamic_n * (dynamic_n + 1u)) / 2u;
                expect(host[t] == expected);
            }
            host.fill(0u);
            stream << out_buf.copy_from(host.data()) << synchronize();
            stream << wf(out_buf, dynamic_n).dispatch(N)
                   << out_buf.copy_to(host.data()) << synchronize();
            for (uint t = 0u; t < N; ++t) {
                uint expected = (t + 10u) + (t + 7u) + ((t & 1u) ? t + 17u : 0u) +
                                (dynamic_n * (dynamic_n + 1u)) / 2u;
                expect(host[t] == expected);
            }
        };
        run_once(cold, 4u);
        run_once(warm, 4u);
        run_once(verified, 4u);
    };

    "spawn_state_machine_and_persistent_threads_execution_parity"_test = [&] {
        constexpr uint N = 128u;
        auto buf_u = device.create_buffer<uint>(N);
        auto buf_f = device.create_buffer<float>(N);
        auto buf_aux = device.create_buffer<uint>(N * 4u);

        // Shared Callable chain with Var<uint>& (UInt&) and BufferVar
        Callable leaf_spawn = [](UInt &io_val, BufferUInt aux, UInt tid, UInt extra) {
            UInt local_k = io_val + extra;
            UInt wb = io_val;
            $await {
                $async("callable_stolen") {
                    $suspend("callable_job0");
                    wb = local_k * 3u + 1u;
                };
                $async("callable_aux") {
                    $for (i, 0u, tid & 3u) {
                        aux.atomic(tid).fetch_add(i + local_k);
                    };
                };
            };
            io_val = wb;
        };
        Callable mid_call = [&](UInt &v, BufferUInt aux, UInt tid) {
            leaf_spawn(v, aux, tid, 5u);
        };

        Coroutine<void(Buffer<uint>, Buffer<float>, Buffer<uint>)> main_coro =
            [&](BufferUInt out_u, BufferFloat out_f, BufferUInt aux) {
                UInt tid = dispatch_id().x;
                // Loop re-entry + conditional write preserving pre-spawn value + bool/struct split + break
                UInt acc = 10u;
                Bool3 b3 = make_bool3(false, false, false);
                Var<SpawnPair> pair;
                pair.a = 1.5f;
                pair.b = 20u;
                UInt stolen_out = 0u;
                $for (step, 0u, 2u) {
                    UInt base = acc + step * 3u;
                    Int signed_cnt = cast<int>(tid % 5u) - 2;// -2, -1, 0, 1, 2 (tests negative clamp & count==0)
                    $await {
                        $async("stolen_branch") {
                            $if (tid == 999999u) { $break; };
                            $suspend("stolen_inner");
                            stolen_out = base + 7u;
                        };
                        $async("sib_branch") {
                            $suspend("sib_inner");
                            $if ((tid & 1u) == 0u) {
                                b3.x = true;
                                pair.a = pair.a + 2.0f;
                            };
                            // Early top-level break test inside static job
                            $if (tid == 0u) { $break; };
                            b3.z = true;
                        };
                        $async("nested_parent") {
                            pair.b = pair.b + base;
                            // Nested $await inside $async with C++ recording-time unrolling
                            $await {
                                for (uint k = 0u; k < 2u; ++k) {
                                    $async(luisa::format("nested_k{}", k)) {
                                        aux.atomic(N + tid).fetch_add(k + 10u);
                                    };
                                }
                            };
                        };
                        for (uint r = 0u; r < 2u; ++r) {
                            $async(luisa::format("unroll_r{}", r)) {
                                UInt cnt = ite(signed_cnt > 0, cast<uint>(signed_cnt), 0u);
                                $if (cnt == 0u) { $break; };
                                $for (j, 0u, cnt) {
                                    $if (j == 1u) { $break; };
                                    aux.atomic(2u * N + tid).fetch_add(j + 100u + r);
                                };
                            };
                        }
                    };
                    acc = stolen_out + (pair.b & 0xffu);
                };
                UInt callable_io = tid;
                mid_call(callable_io, aux, tid);

                // Verify dispatch_id inside side_effect job
                UInt captured_tid = tid;
                $await {
                    $async("side_effect_dispatch_id") {
                        aux.write(3u * N + dispatch_id().x, captured_tid + 1u);
                    };
                };

                out_u.write(tid, acc + callable_io +
                                     ite(b3.x, 1u, 0u) + ite(b3.z, 2u, 0u));
                out_f.write(tid, pair.a);
            };

        auto reference = [&](uint tid) {
            uint acc = 10u;
            bool b3x = false;
            bool b3z = false;
            float pa = 1.5f;
            uint pb = 20u;
            uint stolen_out = 0u;
            uint aux1 = 0u, aux2 = 0u;
            for (uint step = 0u; step < 2u; ++step) {
                uint base = acc + step * 3u;
                int signed_cnt = static_cast<int>(tid % 5u) - 2;
                stolen_out = base + 7u;
                if ((tid & 1u) == 0u) {
                    b3x = true;
                    pa += 2.0f;
                }
                if (tid != 0u) {
                    b3z = true;
                }
                pb += base;
                aux1 += 21u;
                if (signed_cnt > 0) {
                    uint cnt = static_cast<uint>(signed_cnt);
                    for (uint r = 0u; r < 2u; ++r) {
                        for (uint j = 0u; j < cnt; ++j) {
                            if (j == 1u) { break; }
                            aux2 += j + 100u + r;
                        }
                    }
                }
                acc = stolen_out + (pb & 0xffu);
            }
            uint cio = tid;
            uint local_k = cio + 5u;
            uint aux0 = 0u;
            for (uint i = 0u; i < (tid & 3u); ++i) {
                aux0 += i + local_k;
            }
            cio = local_k * 3u + 1u;
            uint aux3 = tid + 1u;
            uint exp_u = acc + cio + (b3x ? 1u : 0u) + (b3z ? 2u : 0u);
            return std::tuple{exp_u, pa, aux0, aux1, aux2, aux3};
        };

        auto clear_buffers = [&] {
            std::vector<uint> zero_u(N, 0u);
            std::vector<float> zero_f(N, 0.0f);
            std::vector<uint> zero_aux(4u * N, 0u);
            stream << buf_u.copy_from(zero_u.data())
                   << buf_f.copy_from(zero_f.data())
                   << buf_aux.copy_from(zero_aux.data())
                   << synchronize();
        };

        auto check_results = [&] {
            std::vector<uint> got_u(N, 0u);
            std::vector<float> got_f(N, 0.0f);
            std::vector<uint> got_aux(4u * N, 0u);
            stream << buf_u.copy_to(got_u.data())
                   << buf_f.copy_to(got_f.data())
                   << buf_aux.copy_to(got_aux.data())
                   << synchronize();
            for (uint t = 0u; t < N; ++t) {
                auto [eu, ef, e0, e1, e2, e3] = reference(t);
                expect(got_u[t] == eu);
                expect(std::fabs(got_f[t] - ef) < 1e-5f);
                expect(got_aux[t] == e0);
                expect(got_aux[N + t] == e1);
                expect(got_aux[2u * N + t] == e2);
                expect(got_aux[3u * N + t] == e3);
            }
        };

        StateMachineCoroScheduler sm{device, main_coro};
        PersistentThreadsCoroScheduler pt{
            device, main_coro,
            PersistentThreadsCoroSchedulerConfig{.thread_count = N, .block_size = 64u}};
        WavefrontCoroScheduler wf{
            device, main_coro,
            WavefrontCoroSchedulerConfig{
                .thread_count = N,
                .report_stats = true,
                .execution_block_size = 64u,
                .child_frame_capacity = 32u}};

        clear_buffers();
        stream << sm(buf_u, buf_f, buf_aux).dispatch(N) << synchronize();
        check_results();

        clear_buffers();
        stream << pt(buf_u, buf_f, buf_aux).dispatch(N) << synchronize();
        check_results();

        {
            ScopedEnvVar verify_queues{"LUISA_CORO_WAVEFRONT_VERIFY_QUEUES", "1"};
            clear_buffers();
            stream << wf(buf_u, buf_f, buf_aux).dispatch(N) << synchronize();
            check_results();
            expect(wf.last_dispatch_stats().collected);
            expect(wf.last_dispatch_stats().generated_count == N);
        }
    };

    "spawn_desugared_chained_builder_and_names"_test = [&] {
        extern Coroutine<void(Buffer<uint>)> make_desugared_spawn_coro();
        auto desugared = make_desugared_spawn_coro();
        const auto &g = desugared.graph();
        expect(g.domain_by_name("sib") != nullptr);
        expect(g.domain_by_name("side_effect_j") != nullptr);
        expect(g.node_by_name("stolen") != nullptr);
        expect(g.spawn_edge_count() == 3u);

        constexpr uint N = 64u;
        auto out_buf = device.create_buffer<uint>(N);
        std::array<uint, N> host{};

        StateMachineCoroScheduler sm{device, desugared};
        PersistentThreadsCoroScheduler pt{
            device, desugared,
            PersistentThreadsCoroSchedulerConfig{.thread_count = N, .block_size = 64u}};
        WavefrontCoroScheduler wf{
            device, desugared,
            WavefrontCoroSchedulerConfig{
                .thread_count = N,
                .execution_block_size = 64u,
                .child_frame_capacity = 16u}};

        host.fill(0u);
        stream << out_buf.copy_from(host.data()) << synchronize();
        stream << sm(out_buf).dispatch(N)
               << out_buf.copy_to(host.data())
               << synchronize();
        for (uint t = 0u; t < N; ++t) {
            expect(host[t] == t + 16u);
        }

        host.fill(0u);
        stream << out_buf.copy_from(host.data()) << synchronize();
        stream << pt(out_buf).dispatch(N)
               << out_buf.copy_to(host.data())
               << synchronize();
        for (uint t = 0u; t < N; ++t) {
            expect(host[t] == t + 16u);
        }

        {
            ScopedEnvVar verify_queues{"LUISA_CORO_WAVEFRONT_VERIFY_QUEUES", "1"};
            host.fill(0u);
            stream << out_buf.copy_from(host.data()) << synchronize();
            stream << wf(out_buf).dispatch(N)
                   << out_buf.copy_to(host.data())
                   << synchronize();
            for (uint t = 0u; t < N; ++t) {
                expect(host[t] == t + 16u);
            }
        }
    };

    "spawn_wavefront_shared_read_omission_and_child_extension"_test = [&] {
        constexpr uint N = 64u;
        constexpr uint child_cap = 16u;
        auto in_v0 = device.create_buffer<float4>(N);
        auto in_v1 = device.create_buffer<float4>(N);
        auto in_tags = device.create_buffer<uint4>(N);
        auto out_buf = device.create_buffer<uint>(N);

        std::vector<float4> host_v0(N);
        std::vector<float4> host_v1(N);
        std::vector<uint4> host_tags(N);
        for (uint t = 0u; t < N; ++t) {
            host_v0[t] = make_float4(static_cast<float>(t + 1u), 2.0f, 3.0f, 4.0f);
            host_v1[t] = make_float4(10.0f, 20.0f, 30.0f, static_cast<float>((t & 7u) + 1u));
            host_tags[t] = make_uint4(t, t * 2u, t * 3u, t + 50u);
        }
        stream << in_v0.copy_from(host_v0.data())
               << in_v1.copy_from(host_v1.data())
               << in_tags.copy_from(host_tags.data())
               << synchronize();

        Coroutine<void(Buffer<float4>, Buffer<float4>, Buffer<uint4>, Buffer<uint>)> coro =
            [](BufferFloat4 v0_buf, BufferFloat4 v1_buf, BufferUInt4 tag_buf, BufferUInt out) {
                UInt tid = dispatch_id().x;
                Float4 v0 = v0_buf.read(tid);
                Float4 v1 = v1_buf.read(tid);
                UInt4 tags = tag_buf.read(tid);
                UInt stolen_out = 0u;
                UInt worker_out = 0u;
                $await {
                    $async("stolen") {
                        $suspend("stolen_step");
                        stolen_out = tid + 5u;
                    };
                    $async("worker") {
                        UInt child_acc = tid * 3u + 1u;
                        $suspend("child_ext_step",
                                 coro_stage("luisa.test.child_spawn.add")
                                     .read_write("acc", child_acc));
                        $suspend("child_post_ext");
                        worker_out = cast<uint>(v0.x + v1.w) + tags.w + child_acc;
                    };
                };
                out.write(tid, stolen_out + worker_out);
            };

        const auto &g = coro.graph();
        expect(g.spawn_edge_count() == 1u) << fatal;
        const auto &se = g.spawn_edge(0u);
        expect(se.jobs.size() == 1u) << fatal;
        const size_t child_d = se.jobs[0].child_domain_id;
        expect(!se.jobs[0].shared_read_mappings.empty());

        WavefrontCoroScheduler wf{
            device, coro,
            WavefrontCoroSchedulerConfig{
                .thread_count = N,
                .report_stats = true,
                .execution_block_size = 64u,
                .child_frame_capacity = child_cap}};

        const auto &child_layout = wf.domain_frame_layout(child_d);
        // total_size() describes the user payload only. Both sides of
        // this comparison must include the seven logical header fields.
        const auto full = CoroFrameStorageLayout::make_runtime_soa(
            g.frame_domain(child_d).frame_desc, child_cap);
        size_t borrowed = 0u;
        for (const auto &m : se.jobs[0].shared_read_mappings) {
            expect(child_layout.field_strides[m.child_field_index] == 0u);
            borrowed += full.field_strides[m.child_field_index];
        }
        expect(borrowed > 0u);
        expect(child_layout.frame_stride + borrowed <= full.frame_stride);
        expect(child_layout.size_bytes < full.size_bytes);

        struct ChildExtStats {
            uint prepare_calls{0u};
            uint prepared_capacity{0u};
            size_t prepared_frame_bytes{0u};
            uint dispatch_visits{0u};
            uint dispatched_capacity{0u};
        };
        auto ext_stats = std::make_shared<ChildExtStats>();

        class ChildAddHandler final : public WavefrontCoroSchedulerExtensionHandler {
            std::shared_ptr<ChildExtStats> _stats;
            Shader1D<ByteBuffer, Buffer<uint>, uint, uint> _shader;

        public:
            ChildAddHandler(WavefrontCoroExtensionPrepareContext &ctx,
                            const WavefrontCoroExtensionStage &stage,
                            std::shared_ptr<ChildExtStats> stats)
                : _stats{std::move(stats)} {
                _stats->prepare_calls++;
                _stats->prepared_capacity = ctx.frame_capacity;
                _stats->prepared_frame_bytes = ctx.frame_desc.total_size();
                auto *desc = &ctx.frame_desc;
                auto *acc = &stage.binding("acc");
                auto fields = stage.dataflow->reconstruct_slots;
                auto writes = stage.dataflow->required_def.slots;
                Kernel1D k = [desc, acc, fields, writes, layout = ctx.frame_layout,
                              soa = ctx.global_memory_soa](
                                 ByteBufferVar storage, BufferUInt indices,
                                 UInt capacity, UInt count) {
                    auto x = dispatch_x();
                    $if (x >= count) { $return(); };
                    auto slot = indices.read(x);
                    auto frame = CoroFrame::create(desc);
                    coro_frame_load_into(frame, storage, slot, capacity, layout, soa,
                                         luisa::span{fields}, false, false);
                    acc->write<uint>(frame, acc->read<uint>(frame) + 100u);
                    coro_frame_store(storage, slot, capacity, frame, layout, soa,
                                     luisa::span{writes}, false, false);
                };
                _shader = ctx.device.compile(k);
            }
            [[nodiscard]] luisa::string_view name() const noexcept override {
                return "test-child-spawn-add";
            }
            void dispatch(const WavefrontCoroExtensionDispatchContext &ctx) noexcept override {
                _stats->dispatch_visits += ctx.frame_count;
                _stats->dispatched_capacity = ctx.frame_capacity;
                ctx.stream << _shader(ctx.frame_buffer, ctx.frame_indices,
                                      ctx.frame_capacity, ctx.frame_count)
                                  .dispatch(ctx.frame_count);
            }
        };

        wf.register_extension_handler(
            stream,
            [&](WavefrontCoroExtensionPrepareContext &ctx,
                const WavefrontCoroExtensionStage &stage)
                -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                if (stage.extension != nullptr &&
                    stage.extension->schema() == "luisa.test.child_spawn.add") {
                    return luisa::make_unique<ChildAddHandler>(ctx, stage, ext_stats);
                }
                return nullptr;
            });

        expect(ext_stats->prepare_calls == 1u);
        expect(ext_stats->prepared_capacity == child_cap);
        expect(ext_stats->prepared_frame_bytes == g.frame_domain(child_d).frame_desc.total_size());

        std::vector<uint> got(N, 0u);
        {
            ScopedEnvVar verify_queues{"LUISA_CORO_WAVEFRONT_VERIFY_QUEUES", "1"};
            stream << out_buf.copy_from(got.data()) << synchronize();
            stream << wf(in_v0, in_v1, in_tags, out_buf).dispatch(N)
                   << out_buf.copy_to(got.data())
                   << synchronize();
        }
        expect(ext_stats->dispatch_visits == N);
        expect(ext_stats->dispatched_capacity == child_cap);
        for (uint t = 0u; t < N; ++t) {
            uint exp_v = (t + 5u) + ((t + 1u) + ((t & 7u) + 1u)) + (t + 50u) + (t * 3u + 1u + 100u);
            expect(got[t] == exp_v);
        }
    };

    "spawn_wavefront_small_pool_saturation_depth2"_test = [&] {
        constexpr uint N = 256u;
        auto out_buf = device.create_buffer<uint>(N);
        auto det_buf = device.create_buffer<uint>(N);

        Coroutine<void(Buffer<uint>, Buffer<uint>)> coro =
            [](BufferUInt out, BufferUInt det) {
                UInt tid = dispatch_id().x;
                UInt acc = tid + 1u;
                $for (iter, 0u, 2u) {
                    UInt base = acc + iter * 5u;
                    UInt j0_res = 0u;
                    UInt j1_res = 0u;
                    $await {
                        $async("j0_stolen") {
                            $suspend("d0_stolen");
                            j0_res = base + 3u;
                        };
                        $async("j1_nested") {
                            UInt inner_acc = base * 2u;
                            $for (r, 0u, 2u) {
                                $suspend("d1_step");
                                UInt sub_out = 0u;
                                $await {
                                    $async("inner_stolen") {
                                        $suspend("d1_stolen");
                                        sub_out = inner_acc + r + 7u;
                                    };
                                    $async("inner_leaf") {
                                        $suspend("d2_step");
                                        inner_acc = inner_acc + 11u;
                                    };
                                };
                                inner_acc = sub_out + (inner_acc & 15u);
                            };
                            j1_res = inner_acc;
                        };
                    };
                    acc = j0_res + j1_res;
                };
                UInt det_val = acc + 17u;
                $await {
                    $async("fire") {
                        $suspend("det_step");
                        det.write(dispatch_id().x, det_val);
                    };
                };
                out.write(tid, acc);
            };

        auto clear_and_run = [&](auto &sched, std::vector<uint> &got_out, std::vector<uint> &got_det) {
            got_out.assign(N, 0u);
            got_det.assign(N, 0u);
            stream << out_buf.copy_from(got_out.data())
                   << det_buf.copy_from(got_det.data())
                   << synchronize();
            stream << sched(out_buf, det_buf).dispatch(N)
                   << out_buf.copy_to(got_out.data())
                   << det_buf.copy_to(got_det.data())
                   << synchronize();
        };

        StateMachineCoroScheduler sm{device, coro};
        PersistentThreadsCoroScheduler pt{
            device, coro,
            PersistentThreadsCoroSchedulerConfig{.thread_count = N, .block_size = 64u}};
        WavefrontCoroScheduler wf32{
            device, coro,
            WavefrontCoroSchedulerConfig{
                .thread_count = N,
                .execution_block_size = 64u,
                .child_frame_capacity = 32u}};
        WavefrontCoroScheduler wf7{
            device, coro,
            WavefrontCoroSchedulerConfig{
                .thread_count = 32u,
                .execution_block_size = 64u,
                .child_frame_capacity = 7u}};

        std::vector<uint> sm_out, sm_det;
        std::vector<uint> pt_out, pt_det;
        std::vector<uint> wf32_out, wf32_det;
        std::vector<uint> wf7_out, wf7_det;

        clear_and_run(sm, sm_out, sm_det);
        clear_and_run(pt, pt_out, pt_det);
        {
            ScopedEnvVar verify_queues{"LUISA_CORO_WAVEFRONT_VERIFY_QUEUES", "1"};
            clear_and_run(wf32, wf32_out, wf32_det);
            clear_and_run(wf7, wf7_out, wf7_det);
        }

        for (uint t = 0u; t < N; ++t) {
            expect(pt_out[t] == sm_out[t]);
            expect(pt_det[t] == sm_det[t]);
            expect(wf32_out[t] == sm_out[t]);
            expect(wf32_det[t] == sm_det[t]);
            expect(wf7_out[t] == sm_out[t]);
            expect(wf7_det[t] == sm_det[t]);
            expect(sm_det[t] == sm_out[t] + 17u);
        }
    };

    "spawn_wavefront_domain0_compaction_with_live_joined_children"_test = [&] {
        constexpr uint N = 256u;
        auto out_buf = device.create_buffer<uint>(N);

        Coroutine<void(Buffer<uint>)> coro =
            [](BufferUInt out) {
                UInt tid = dispatch_id().x;
                $if ((tid & 1u) == 0u) {
                    $suspend("fast_exit");
                    out.write(tid, tid * 5u + 3u);
                } $else {
                    UInt shared_val = tid * 13u + 7u;
                    UInt r0 = 0u;
                    UInt r1 = 0u;
                    $await {
                        $async("stolen_half") {
                            $suspend("d0_stolen_a");
                            UInt tmp = shared_val + 50u;
                            $suspend("d0_stolen_b");
                            r0 = tmp + 50u;
                        };
                        $async("child_half") {
                            $suspend("child_a");
                            UInt c = shared_val * 2u;
                            $suspend("child_b");
                            r1 = c + shared_val + 17u;
                        };
                    };
                    $suspend("post_join");
                    out.write(tid, r0 + r1 + shared_val);
                };
            };

        for (const auto &b : coro.graph().boundaries()) {
            expect(b.extensions.empty());
            expect(b.stages.empty());
        }

        auto run_and_read = [&](auto &sched) {
            std::vector<uint> got(N, 0u);
            stream << out_buf.copy_from(got.data()) << synchronize();
            stream << sched(out_buf).dispatch(N)
                   << out_buf.copy_to(got.data())
                   << synchronize();
            return got;
        };

        StateMachineCoroScheduler sm{device, coro};
        auto expected = run_and_read(sm);
        for (uint t = 0u; t < N; ++t) {
            if ((t & 1u) == 0u) {
                expect(expected[t] == t * 5u + 3u);
            } else {
                const uint sv = t * 13u + 7u;
                expect(expected[t] == (sv + 100u) + (sv * 3u + 17u) + sv);
            }
        }

        // 1. Compacting + incremental + fused + VERIFY_QUEUES, forcing refill compaction
        //    while earlier threads' joined children are still live in child domain.
        {
            WavefrontCoroSchedulerConfig cfg;
            cfg.thread_count = 64u;
            cfg.refill_threshold = 48u;
            cfg.frame_buffer_compaction = true;
            cfg.largest_continuation_first = true;
            cfg.incremental_continuation_counts = true;
            cfg.fused_continuation_counts = true;
            cfg.report_stats = true;
            cfg.execution_block_size = 64u;
            cfg.child_frame_capacity = 128u;
            WavefrontCoroScheduler wf_fused{device, coro, cfg};
            ScopedEnvVar verify_queues{"LUISA_CORO_WAVEFRONT_VERIFY_QUEUES", "1"};
            auto got = run_and_read(wf_fused);
            expect(wf_fused.last_dispatch_stats().compact_scan_count > 0u);
            for (uint t = 0u; t < N; ++t) { expect(got[t] == expected[t]); }
        }

        // 2. Compacting + incremental + non-fused count publication + VERIFY_QUEUES.
        {
            WavefrontCoroSchedulerConfig cfg;
            cfg.thread_count = 64u;
            cfg.refill_threshold = 48u;
            cfg.frame_buffer_compaction = true;
            cfg.largest_continuation_first = true;
            cfg.incremental_continuation_counts = true;
            cfg.fused_continuation_counts = false;
            cfg.report_stats = true;
            cfg.execution_block_size = 64u;
            cfg.child_frame_capacity = 128u;
            WavefrontCoroScheduler wf_nonfused{device, coro, cfg};
            ScopedEnvVar verify_queues{"LUISA_CORO_WAVEFRONT_VERIFY_QUEUES", "1"};
            auto got = run_and_read(wf_nonfused);
            expect(wf_nonfused.last_dispatch_stats().compact_scan_count > 0u);
            for (uint t = 0u; t < N; ++t) { expect(got[t] == expected[t]); }
        }

        // 3. Legacy gather_by_sorting (non-incremental, non-greedy).
        {
            WavefrontCoroSchedulerConfig cfg;
            cfg.thread_count = 64u;
            cfg.refill_threshold = 48u;
            cfg.frame_buffer_compaction = false;
            cfg.gather_by_sorting = true;
            cfg.largest_continuation_first = false;
            cfg.incremental_continuation_counts = false;
            cfg.fused_continuation_counts = false;
            cfg.execution_block_size = 64u;
            cfg.child_frame_capacity = 128u;
            WavefrontCoroScheduler wf_sort{device, coro, cfg};
            auto got = run_and_read(wf_sort);
            for (uint t = 0u; t < N; ++t) { expect(got[t] == expected[t]); }
        }

        // 4. Legacy gather_shader + compaction (non-incremental, non-greedy).
        {
            WavefrontCoroSchedulerConfig cfg;
            cfg.thread_count = 64u;
            cfg.refill_threshold = 48u;
            cfg.frame_buffer_compaction = true;
            cfg.gather_by_sorting = false;
            cfg.largest_continuation_first = false;
            cfg.incremental_continuation_counts = false;
            cfg.fused_continuation_counts = false;
            cfg.report_stats = true;
            cfg.execution_block_size = 64u;
            cfg.child_frame_capacity = 128u;
            WavefrontCoroScheduler wf_legacy_compact{device, coro, cfg};
            auto got = run_and_read(wf_legacy_compact);
            expect(wf_legacy_compact.last_dispatch_stats().compact_scan_count > 0u);
            for (uint t = 0u; t < N; ++t) { expect(got[t] == expected[t]); }
        }
    };

    "spawn_wavefront_production_scheduling_policies"_test = [&] {
        constexpr uint N = 512u;
        auto out_buf = device.create_buffer<uint>(N);

        Coroutine<void(Buffer<uint>)> coro =
            [](BufferUInt out) {
                UInt tid = dispatch_id().x;
                UInt sort_hint = tid & 7u;
                $suspend("d0_pre_spawn", coro_frame_export("coro_hint", sort_hint));
                UInt shared_v = tid * 3u + sort_hint;
                UInt c_res = 0u;
                $await {
                    $async("policy_child") {
                        $suspend("policy_child_mid");
                        c_res = shared_v * 2u + 11u;
                    };
                };
                $suspend("d0_post_spawn");
                out.write(tid, shared_v + c_res);
            };

        for (const auto &b : coro.graph().boundaries()) {
            expect(b.extensions.empty());
            expect(b.stages.empty());
        }

        auto run_and_read = [&](auto &sched) {
            std::vector<uint> got(N, 0u);
            stream << out_buf.copy_from(got.data()) << synchronize();
            stream << sched(out_buf).dispatch(N)
                   << out_buf.copy_to(got.data())
                   << synchronize();
            return got;
        };

        StateMachineCoroScheduler sm{device, coro};
        auto expected = run_and_read(sm);

        // Incremental + refill_continuations + collect_continuations +
        // block_local_sorts + parallel shader_compile_threads = 4.
        {
            WavefrontCoroSchedulerConfig cfg;
            cfg.thread_count = 512u;
            cfg.refill_threshold = 256u;
            cfg.frame_buffer_compaction = true;
            cfg.largest_continuation_first = true;
            cfg.incremental_continuation_counts = true;
            cfg.fused_continuation_counts = true;
            cfg.execution_block_size = 64u;
            cfg.shader_compile_threads = 4u;
            cfg.child_frame_capacity = 256u;
            cfg.refill_continuations = {"d0_pre_spawn"};
            cfg.collect_continuations = {"d0_post_spawn"};
            cfg.block_local_sorts.push_back(WavefrontCoroBlockSort{
                .continuation = "d0_pre_spawn",
                .bucket = [](const WavefrontCoroSortInput &in) -> UInt {
                    return in.read<uint>("coro_hint") & 7u;
                }});
            WavefrontCoroScheduler wf{device, coro, cfg};
            ScopedEnvVar verify_queues{"LUISA_CORO_WAVEFRONT_VERIFY_QUEUES", "1"};
            auto got = run_and_read(wf);
            for (uint t = 0u; t < N; ++t) { expect(got[t] == expected[t]); }
        }

        // Hint-field sorting on domain 0 (with gather_by_sorting = true).
        {
            WavefrontCoroSchedulerConfig cfg;
            cfg.thread_count = 512u;
            cfg.frame_buffer_compaction = true;
            cfg.gather_by_sorting = true;
            cfg.largest_continuation_first = true;
            cfg.incremental_continuation_counts = false;
            cfg.fused_continuation_counts = false;
            cfg.execution_block_size = 64u;
            cfg.child_frame_capacity = 128u;
            cfg.hint_range = 8u;
            cfg.hint_fields = {"d0_pre_spawn"};
            WavefrontCoroScheduler wf{device, coro, cfg};
            auto got = run_and_read(wf);
            for (uint t = 0u; t < N; ++t) { expect(got[t] == expected[t]); }
        }
    };

    "spawn_parent_extension_retains_borrowed_and_return_fields_only_until_join"_test = [] {
        Coroutine<void(Buffer<uint>)> coro = [](BufferUInt output) {
            UInt tid = dispatch_x();
            UInt shared = output.read(tid);
            UInt lhs = 0u;
            UInt rhs = 0u;
            $await {
                $async("left") {
                    UInt page = tid + 1u;
                    $suspend("primary_wait", coro_stage("luisa.test.parent.page")
                                                 .read("page", page)
                                                 .blocking_async());
                    lhs = page;
                };
                $async("right") {
                    $suspend("side_wait");
                    rhs = shared + 3u;
                };
            };
            UInt answer = lhs + rhs;
            $suspend("following", coro_stage("luisa.test.following").read("answer", answer));
            output.write(tid, answer);
        };
        const auto &graph = coro.graph();
        const auto &site = graph.spawn_edge(0u);
        expect(site.has_stolen_job && site.jobs.size() == 1u) << fatal;
        const auto &reads = site.jobs.front().shared_read_mappings;
        const auto &writes = graph.join_edge(0u).writeback_mappings;
        expect(!reads.empty() && !writes.empty()) << fatal;

        const auto io = coro_frame_make_io_plan(
            graph, graph.frame_domain(0u).frame_desc.frame_field_count());
        const luisa::compute::coro::detail::WavefrontExtensionRelocation parked{graph};
        auto has = [](const auto &v, size_t f) {
            return std::find(v.begin(), v.end(), f) != v.end();
        };
        bool inside = false;
        bool outside = false;
        for (const auto &boundary : graph.boundaries()) {
            if (boundary.stages.empty()) { continue; }
            const auto &stage = boundary.stages.front();
            const auto fields = parked.fields(io, boundary.to_index, stage);
            const bool active = graph.node(boundary.to_index).name == "primary_wait";
            inside |= active;
            outside |= !active;
            auto check = [&](const auto &mappings) {
                for (auto &m : mappings) {
                    const auto f = m.parent_field_index;
                    expect(!has(stage.reconstruct_slots, f));
                    expect(has(fields, f) == (active || has(stage.live_in.slots, f)));
                }
            };
            check(reads);
            check(writes);
            expect(has(fields, 6u));
        }
        expect(inside && outside);
    };

    "spawn_wavefront_deferred_and_blocking_async_both_domains"_test = [&] {
        constexpr uint N = 128u;
        auto out_buf = device.create_buffer<uint>(N);

        Coroutine<void(Buffer<uint>)> coro =
            [](BufferUInt out) {
                UInt tid = dispatch_id().x;
                UInt d0_val = tid + 10u;
                $suspend("d0_async_cut",
                         coro_stage("luisa.test.spawn.d0_async")
                             .read_write("val", d0_val)
                             .blocking_async());
                UInt child_res = 0u;
                $await {
                    $async("async_child") {
                        UInt c_val = d0_val * 2u;
                        $suspend("child_async_cut",
                                 coro_stage("luisa.test.spawn.child_async")
                                     .read_write("val", c_val)
                                     .blocking_async());
                        child_res = c_val + 1u;
                    };
                };
                out.write(tid, d0_val + child_res);
            };

        struct AsyncStats {
            uint submit_visits{0u};
            uint publish_visits{0u};
        };
        auto d0_stats = std::make_shared<AsyncStats>();
        auto child_stats = std::make_shared<AsyncStats>();

        class DeferredAsyncAddHandler final : public WavefrontCoroSchedulerExtensionHandler {
            luisa::string _name;
            uint _delta;
            std::shared_ptr<AsyncStats> _stats;
            Shader1D<ByteBuffer, Buffer<uint>, uint, uint> _shader;
            struct Pending {
                WavefrontCoroAsyncBatchTicket ticket{};
                uint polls_remaining{0u};
            };
            luisa::vector<Pending> _pending;

        public:
            DeferredAsyncAddHandler(luisa::string name, uint delta,
                                    WavefrontCoroExtensionPrepareContext &ctx,
                                    const WavefrontCoroExtensionStage &stage,
                                    std::shared_ptr<AsyncStats> stats)
                : _name{std::move(name)}, _delta{delta}, _stats{std::move(stats)} {
                auto *desc = &ctx.frame_desc;
                auto *val = &stage.binding("val");
                auto fields = stage.dataflow->reconstruct_slots;
                auto writes = stage.dataflow->required_def.slots;
                Kernel1D k = [desc, val, delta, fields, writes,
                              layout = ctx.frame_layout, soa = ctx.global_memory_soa](
                                 ByteBufferVar storage, BufferUInt indices,
                                 UInt capacity, UInt count) {
                    auto x = dispatch_x();
                    $if (x >= count) { $return(); };
                    auto slot = indices.read(x);
                    auto frame = CoroFrame::create(desc);
                    coro_frame_load_into(frame, storage, slot, capacity, layout, soa,
                                         luisa::span{fields}, false, false);
                    val->write<uint>(frame, val->read<uint>(frame) + delta);
                    coro_frame_store(storage, slot, capacity, frame, layout, soa,
                                     luisa::span{writes}, false, false);
                };
                _shader = ctx.device.compile(k);
            }
            [[nodiscard]] luisa::string_view name() const noexcept override { return _name; }
            [[nodiscard]] WavefrontCoroExtensionExecution execution() const noexcept override {
                return WavefrontCoroExtensionExecution::blocking_async;
            }
            [[nodiscard]] bool defer_while_other_queues_nonempty() const noexcept override {
                return true;
            }
            [[nodiscard]] bool supports_command_list() const noexcept override { return true; }
            [[nodiscard]] uint max_async_in_flight_batches() const noexcept override { return 2u; }
            [[nodiscard]] bool submit_async(const WavefrontCoroExtensionDispatchContext &ctx) noexcept override {
                _stats->submit_visits += ctx.frame_count;
                _pending.push_back(Pending{.ticket = ctx.async_ticket, .polls_remaining = 1u});
                return true;
            }
            [[nodiscard]] bool poll_async_ready(WavefrontCoroAsyncBatchTicket &out_ticket) noexcept override {
                for (size_t i = 0u; i < _pending.size(); ++i) {
                    if (_pending[i].polls_remaining == 0u) {
                        out_ticket = _pending[i].ticket;
                        _pending.erase(_pending.begin() + static_cast<std::ptrdiff_t>(i));
                        return true;
                    }
                    --_pending[i].polls_remaining;
                }
                return false;
            }
            [[nodiscard]] bool wait_async_any(WavefrontCoroAsyncBatchTicket &out_ticket) noexcept override {
                if (_pending.empty()) { return false; }
                out_ticket = _pending.front().ticket;
                _pending.erase(_pending.begin());
                return true;
            }
            void publish_async(const WavefrontCoroAsyncPublishContext &ctx) noexcept override {
                _stats->publish_visits += ctx.frame_count;
                ctx.command_list << _shader(ctx.frame_buffer, ctx.frame_indices,
                                            ctx.frame_capacity, ctx.frame_count)
                                        .dispatch(ctx.frame_count);
            }
        };

        WavefrontCoroSchedulerConfig cfg;
        cfg.thread_count = 64u;
        cfg.refill_threshold = 32u;
        cfg.frame_buffer_compaction = true;
        cfg.largest_continuation_first = true;
        cfg.incremental_continuation_counts = true;
        cfg.fused_continuation_counts = true;
        cfg.execution_block_size = 64u;
        cfg.max_async_in_flight_batches = 2u;
        cfg.child_frame_capacity = 32u;
        WavefrontCoroScheduler wf{device, coro, cfg};
        wf.register_extension_handler(
            stream,
            [&](WavefrontCoroExtensionPrepareContext &ctx,
                const WavefrontCoroExtensionStage &stage)
                -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                if (stage.extension == nullptr) { return nullptr; }
                if (stage.extension->schema() == "luisa.test.spawn.d0_async") {
                    return luisa::make_unique<DeferredAsyncAddHandler>(
                        "d0-async-add", 100u, ctx, stage, d0_stats);
                }
                if (stage.extension->schema() == "luisa.test.spawn.child_async") {
                    return luisa::make_unique<DeferredAsyncAddHandler>(
                        "child-async-add", 500u, ctx, stage, child_stats);
                }
                return nullptr;
            });

        std::vector<uint> got(N, 0u);
        {
            ScopedEnvVar verify_queues{"LUISA_CORO_WAVEFRONT_VERIFY_QUEUES", "1"};
            stream << out_buf.copy_from(got.data()) << synchronize();
            stream << wf(out_buf).dispatch(N)
                   << out_buf.copy_to(got.data())
                   << synchronize();
        }
        expect(d0_stats->submit_visits == N);
        expect(d0_stats->publish_visits == N);
        expect(child_stats->submit_visits == N);
        expect(child_stats->publish_visits == N);
        for (uint t = 0u; t < N; ++t) {
            const uint d0_v = t + 10u + 100u;
            const uint c_v = d0_v * 2u + 500u + 1u;
            expect(got[t] == d0_v + c_v);
        }
    };

    "spawn_shared_ref_callable_writes_distinct_parent_captures"_test = [&] {
        constexpr uint N = 64u;
        auto out_buf = device.create_buffer<uint>(4u * N);

        for (bool suspend_inside : {false, true}) {
            Callable<void(uint &)> bump = [suspend_inside](UInt &value) {
                if (suspend_inside) {
                    $suspend("bump_mid");
                }
                value = value + 10u;
            };
            Coroutine<void(Buffer<uint>)> coro = [&](BufferUInt out) {
                UInt tid = dispatch_id().x;
                UInt a = tid + 1u;
                UInt b = tid + 100u;
                UInt2 pair = make_uint2(tid + 200u, tid + 300u);
                $await {
                    $async("update_all") {
                        $suspend("child_mid");
                        bump(a);
                        bump(b);
                        bump(pair.x);
                        bump(pair.y);
                    };
                };
                out.write(4u * tid + 0u, a);
                out.write(4u * tid + 1u, b);
                out.write(4u * tid + 2u, pair.x);
                out.write(4u * tid + 3u, pair.y);
            };

            auto check_scheduler = [&](auto &sched) {
                std::vector<uint> got(4u * N, 0u);
                stream << out_buf.copy_from(got.data()) << synchronize();
                stream << sched(out_buf).dispatch(N)
                       << out_buf.copy_to(got.data())
                       << synchronize();
                for (uint t = 0u; t < N; ++t) {
                    expect(got[4u * t + 0u] == t + 11u);
                    expect(got[4u * t + 1u] == t + 110u);
                    expect(got[4u * t + 2u] == t + 210u);
                    expect(got[4u * t + 3u] == t + 310u);
                }
            };

            StateMachineCoroScheduler sm{device, coro};
            check_scheduler(sm);

            WavefrontCoroScheduler wf{
                device, coro,
                WavefrontCoroSchedulerConfig{
                    .thread_count = 16u,
                    .execution_block_size = 32u,
                    .child_frame_capacity = 7u}};
            check_scheduler(wf);
        }
    };

    "spawn_wavefront_rejects_stale_and_wrong_slot_async_tickets"_test = [&] {
        enum class FaultKind { stale, wrong_slot };
        struct ProbeCounts {
            uint submitted{0u};
            uint published{0u};
            uint invalid{0u};
            uint premature{0u};
            uint mismatched{0u};
            bool injected{false};
        };
        class TicketProbe final : public WavefrontCoroSchedulerExtensionHandler {
            ProbeCounts &_counts;
            FaultKind _fault;
            WavefrontCoroAsyncBatchTicket _current{};
            WavefrontCoroAsyncBatchTicket _previous{};
            bool _pending{false};
            bool _ready{false};

        public:
            TicketProbe(ProbeCounts &counts, FaultKind fault) noexcept
                : _counts{counts}, _fault{fault} {}
            [[nodiscard]] luisa::string_view name() const noexcept override { return "wf-ticket-probe"; }
            [[nodiscard]] WavefrontCoroExtensionExecution execution() const noexcept override {
                return WavefrontCoroExtensionExecution::blocking_async;
            }
            [[nodiscard]] bool supports_command_list() const noexcept override { return true; }
            [[nodiscard]] uint max_async_in_flight_batches() const noexcept override { return 1u; }
            [[nodiscard]] bool submit_async(const WavefrontCoroExtensionDispatchContext &ctx) noexcept override {
                ++_counts.submitted;
                _current = ctx.async_ticket;
                if (_pending || !_current.valid() || _current.slot_index != 0u ||
                    (_counts.published > 0u && _current == _previous)) {
                    ++_counts.invalid;
                }
                _pending = true;
                _ready = false;
                return true;
            }
            [[nodiscard]] bool poll_async_ready(WavefrontCoroAsyncBatchTicket &ticket) noexcept override {
                if (!_pending || _ready || _counts.published == 0u || _counts.injected) {
                    return false;
                }
                _counts.injected = true;
                ticket = _previous;
                if (_fault == FaultKind::wrong_slot) {
                    ticket = _current;
                    ++ticket.slot_index;
                }
                return true;
            }
            [[nodiscard]] bool wait_async_any(WavefrontCoroAsyncBatchTicket &ticket) noexcept override {
                if (!_pending) { return false; }
                if (poll_async_ready(ticket)) { return true; }
                _ready = true;
                ticket = _current;
                return true;
            }
            void publish_async(const WavefrontCoroAsyncPublishContext &ctx) noexcept override {
                ++_counts.published;
                if (!_pending || !_ready) { ++_counts.premature; }
                if (!(ctx.async_ticket == _current)) { ++_counts.mismatched; }
                _previous = ctx.async_ticket;
                _pending = false;
            }
        };

        constexpr uint N = 73u;
        auto out_buf = device.create_buffer<uint>(N);
        for (bool use_spawn : {false, true}) {
            for (FaultKind fault : {FaultKind::stale, FaultKind::wrong_slot}) {
                Coroutine<void(Buffer<uint>)> coro = [use_spawn](BufferUInt out) {
                    UInt tid = dispatch_id().x;
                    UInt value = tid + 10u;
                    auto body = [&] {
                        UInt payload = value * 2u;
                        $suspend("async_cut",
                                 coro_stage("luisa.test.spawn.ticket_probe")
                                     .read("payload", payload)
                                     .blocking_async());
                        value = payload + 3u;
                    };
                    if (use_spawn) {
                        $await {
                            $async("delayed") {
                                body();
                            };
                        };
                    } else {
                        body();
                    }
                    out.write(tid, value);
                };
                ProbeCounts counts{};
                WavefrontCoroSchedulerConfig cfg;
                cfg.thread_count = 16u;
                cfg.execution_block_size = 32u;
                cfg.child_frame_capacity = 5u;
                cfg.max_async_in_flight_batches = 1u;
                WavefrontCoroScheduler wf{device, coro, cfg};
                wf.register_extension_handler(
                    stream,
                    [&](WavefrontCoroExtensionPrepareContext &,
                        const WavefrontCoroExtensionStage &stage)
                        -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                        if (stage.extension != nullptr &&
                            stage.extension->schema() == "luisa.test.spawn.ticket_probe") {
                            return luisa::make_unique<TicketProbe>(counts, fault);
                        }
                        return nullptr;
                    });
                std::vector<uint> got(N, 0u);
                stream << out_buf.copy_from(got.data()) << synchronize();
                stream << wf(out_buf).dispatch(N)
                       << out_buf.copy_to(got.data())
                       << synchronize();
                expect(counts.injected);
                expect(counts.submitted > 1u);
                expect(counts.submitted == counts.published);
                expect(counts.invalid == 0u);
                expect(counts.premature == 0u);
                expect(counts.mismatched == 0u);
                for (uint t = 0u; t < N; ++t) {
                    expect(got[t] == 2u * (t + 10u) + 3u);
                }
            }
        }
    };

    "spawn_wavefront_shared_async_domain_same_and_cross_frame_domains"_test = [&] {
        struct SharedDomainCounts {
            uint in_flight{0u};
            uint peak{0u};
            uint collisions{0u};
            uint invalid{0u};
            uint submitted{0u};
            uint published{0u};
            uint even_frames{0u};
            uint odd_frames{0u};
            std::array<uint, 4u> slot_owners{};
        };
        class SharedDomainProbe final : public WavefrontCoroSchedulerExtensionHandler {
            SharedDomainCounts &_counts;
            uint _limit;
            bool _is_even;
            luisa::vector<WavefrontCoroAsyncBatchTicket> _pending;

        public:
            SharedDomainProbe(SharedDomainCounts &counts, uint limit, bool is_even) noexcept
                : _counts{counts}, _limit{limit}, _is_even{is_even} {}
            [[nodiscard]] luisa::string_view name() const noexcept override {
                return _is_even ? "shared-dom-even" : "shared-dom-odd";
            }
            [[nodiscard]] WavefrontCoroExtensionExecution execution() const noexcept override {
                return WavefrontCoroExtensionExecution::blocking_async;
            }
            [[nodiscard]] bool supports_command_list() const noexcept override { return true; }
            [[nodiscard]] uint max_async_in_flight_batches() const noexcept override { return _limit; }
            [[nodiscard]] bool submit_async(const WavefrontCoroExtensionDispatchContext &ctx) noexcept override {
                ++_counts.submitted;
                if (_is_even) { _counts.even_frames += ctx.frame_count; }
                else { _counts.odd_frames += ctx.frame_count; }
                const auto tk = ctx.async_ticket;
                if (!tk.valid() || tk.slot_index >= _limit) {
                    ++_counts.invalid;
                } else {
                    if (_counts.slot_owners[tk.slot_index] != 0u) { ++_counts.collisions; }
                    ++_counts.slot_owners[tk.slot_index];
                }
                ++_counts.in_flight;
                _counts.peak = std::max(_counts.peak, _counts.in_flight);
                _pending.push_back(tk);
                return true;
            }
            [[nodiscard]] bool poll_async_ready(WavefrontCoroAsyncBatchTicket &) noexcept override {
                return false;
            }
            [[nodiscard]] bool wait_async_any(WavefrontCoroAsyncBatchTicket &tk) noexcept override {
                if (_pending.empty()) { return false; }
                tk = _pending.front();
                return true;
            }
            void publish_async(const WavefrontCoroAsyncPublishContext &ctx) noexcept override {
                ++_counts.published;
                if (!_pending.empty() && ctx.async_ticket == _pending.front()) {
                    const uint s = _pending.front().slot_index;
                    if (s < _counts.slot_owners.size() && _counts.slot_owners[s] > 0u) {
                        --_counts.slot_owners[s];
                    }
                    _pending.erase(_pending.begin());
                } else {
                    ++_counts.invalid;
                }
                if (_counts.in_flight > 0u) { --_counts.in_flight; }
            }
        };

        constexpr uint N = 73u;
        auto out_buf = device.create_buffer<uint>(N);

        // (a) Two stages in same domain (both domain-0 and $await child) sharing a 1-slot async_domain.
        for (bool use_spawn : {false, true}) {
            Coroutine<void(Buffer<uint>)> coro = [use_spawn](BufferUInt out) {
                UInt tid = dispatch_id().x;
                UInt val = tid + 10u;
                auto body = [&] {
                    UInt p = val * 2u;
                    $if ((tid & 1u) == 0u) {
                        $suspend("even_cut",
                                 coro_stage("luisa.test.shared.even")
                                     .read("p", p)
                                     .blocking_async()
                                     .async_domain("luisa.test.shared_cache"));
                    } $else {
                        $suspend("odd_cut",
                                 coro_stage("luisa.test.shared.odd")
                                     .read("p", p)
                                     .blocking_async()
                                     .async_domain("luisa.test.shared_cache"));
                    };
                    val = p + 3u;
                };
                if (use_spawn) {
                    $await {
                        $async("shared_child") { body(); };
                    };
                } else {
                    body();
                }
                out.write(tid, val);
            };
            SharedDomainCounts counts{};
            WavefrontCoroSchedulerConfig cfg;
            cfg.thread_count = 16u;
            cfg.child_frame_capacity = 5u;
            cfg.execution_block_size = 32u;
            cfg.max_async_in_flight_batches = 1u;
            WavefrontCoroScheduler wf{device, coro, cfg};
            wf.register_extension_handler(
                stream,
                [&](WavefrontCoroExtensionPrepareContext &,
                    const WavefrontCoroExtensionStage &stage)
                    -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                    if (stage.extension == nullptr) { return nullptr; }
                    if (stage.extension->schema() == "luisa.test.shared.even") {
                        return luisa::make_unique<SharedDomainProbe>(counts, 1u, true);
                    }
                    if (stage.extension->schema() == "luisa.test.shared.odd") {
                        return luisa::make_unique<SharedDomainProbe>(counts, 1u, false);
                    }
                    return nullptr;
                });
            std::vector<uint> got(N, 0u);
            stream << out_buf.copy_from(got.data()) << synchronize();
            stream << wf(out_buf).dispatch(N) << out_buf.copy_to(got.data()) << synchronize();
            expect(counts.peak == 1u);
            expect(counts.collisions == 0u);
            expect(counts.invalid == 0u);
            expect(counts.submitted == counts.published);
            expect(counts.even_frames == (N + 1u) / 2u);
            expect(counts.odd_frames == N / 2u);
            for (uint t = 0u; t < N; ++t) { expect(got[t] == 2u * (t + 10u) + 3u); }
        }

        // (b) Cross-frame-domain: Domain 0 stage + $await child-domain stage sharing 1-slot async_domain.
        {
            Coroutine<void(Buffer<uint>)> cross_coro = [](BufferUInt out) {
                UInt tid = dispatch_id().x;
                UInt d0_v = tid + 5u;
                $suspend("d0_shared",
                         coro_stage("luisa.test.cross.d0")
                             .read("v", d0_v)
                             .blocking_async()
                             .async_domain("luisa.test.cross_vt_cache"));
                UInt c_res = 0u;
                $await {
                    $async("cross_child") {
                        UInt cv = d0_v * 3u;
                        $suspend("child_shared",
                                 coro_stage("luisa.test.cross.child")
                                     .read("v", cv)
                                     .blocking_async()
                                     .async_domain("luisa.test.cross_vt_cache"));
                        c_res = cv + 7u;
                    };
                };
                out.write(tid, d0_v + c_res);
            };
            SharedDomainCounts counts{};
            WavefrontCoroSchedulerConfig cfg;
            cfg.thread_count = 16u;
            cfg.child_frame_capacity = 8u;
            cfg.execution_block_size = 32u;
            cfg.max_async_in_flight_batches = 2u;
            WavefrontCoroScheduler wf{device, cross_coro, cfg};
            wf.register_extension_handler(
                stream,
                [&](WavefrontCoroExtensionPrepareContext &,
                    const WavefrontCoroExtensionStage &stage)
                    -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                    if (stage.extension == nullptr) { return nullptr; }
                    if (stage.extension->schema() == "luisa.test.cross.d0") {
                        return luisa::make_unique<SharedDomainProbe>(counts, 1u, true);
                    }
                    if (stage.extension->schema() == "luisa.test.cross.child") {
                        return luisa::make_unique<SharedDomainProbe>(counts, 1u, false);
                    }
                    return nullptr;
                });
            std::vector<uint> got(N, 0u);
            stream << out_buf.copy_from(got.data()) << synchronize();
            stream << wf(out_buf).dispatch(N) << out_buf.copy_to(got.data()) << synchronize();
            expect(counts.peak == 1u);
            expect(counts.collisions == 0u);
            expect(counts.invalid == 0u);
            expect(counts.submitted == counts.published);
            expect(counts.even_frames == N);
            expect(counts.odd_frames == N);
            for (uint t = 0u; t < N; ++t) {
                const uint d0 = t + 5u;
                expect(got[t] == d0 + (d0 * 3u + 7u));
            }
        }
    };

    "spawn_wavefront_global_async_cap_and_live_snapshot"_test = [&] {
        struct CapCounts {
            uint expected_slots{0u};
            uint in_flight{0u};
            uint peak{0u};
            uint invalid_snapshots{0u};
            uint collisions{0u};
            uint submitted{0u};
            uint published{0u};
            std::array<uint, 2u> owners{};
        };
        class CapProbe final : public WavefrontCoroSchedulerExtensionHandler {
            CapCounts &_c;
            uint _cache_idx;
            luisa::vector<WavefrontCoroAsyncBatchTicket> _pending;

        public:
            CapProbe(CapCounts &c, uint cache_idx) noexcept : _c{c}, _cache_idx{cache_idx} {}
            [[nodiscard]] luisa::string_view name() const noexcept override { return "wf-cap-probe"; }
            [[nodiscard]] WavefrontCoroExtensionExecution execution() const noexcept override {
                return WavefrontCoroExtensionExecution::blocking_async;
            }
            [[nodiscard]] bool supports_command_list() const noexcept override { return true; }
            [[nodiscard]] uint max_async_in_flight_batches() const noexcept override { return 1u; }
            [[nodiscard]] bool submit_async(const WavefrontCoroExtensionDispatchContext &ctx) noexcept override {
                const auto &s = ctx.scheduler_snapshot;
                if (!s.valid || s.max_async_batch_slots != _c.expected_slots ||
                    s.in_flight_async_batches > s.max_async_batch_slots) {
                    ++_c.invalid_snapshots;
                }
                if (_c.owners[_cache_idx]++ != 0u) { ++_c.collisions; }
                ++_c.submitted;
                ++_c.in_flight;
                _c.peak = std::max(_c.peak, _c.in_flight);
                _pending.push_back(ctx.async_ticket);
                return true;
            }
            [[nodiscard]] bool poll_async_ready(WavefrontCoroAsyncBatchTicket &) noexcept override { return false; }
            [[nodiscard]] bool wait_async_any(WavefrontCoroAsyncBatchTicket &tk) noexcept override {
                if (_pending.empty()) { return false; }
                tk = _pending.front();
                return true;
            }
            void publish_async(const WavefrontCoroAsyncPublishContext &ctx) noexcept override {
                const auto &s = ctx.scheduler_snapshot;
                if (!s.valid || s.max_async_batch_slots != _c.expected_slots ||
                    s.in_flight_async_batches > s.max_async_batch_slots) {
                    ++_c.invalid_snapshots;
                }
                if (!_pending.empty() && ctx.async_ticket == _pending.front()) {
                    _pending.erase(_pending.begin());
                    --_c.owners[_cache_idx];
                }
                ++_c.published;
                if (_c.in_flight > 0u) { --_c.in_flight; }
            }
        };

        constexpr uint N = 73u;
        auto out_buf = device.create_buffer<uint>(N);
        for (bool use_spawn : {false, true}) {
            for (uint cap_limit : {1u, 2u}) {
                Coroutine<void(Buffer<uint>)> coro = [use_spawn](BufferUInt out) {
                    UInt tid = dispatch_id().x;
                    UInt val = tid + 10u;
                    auto body = [&] {
                        UInt p = val * 2u;
                        $if ((tid & 1u) == 0u) {
                            $suspend("ev", coro_stage("luisa.test.wfcap.ev").read("p", p).blocking_async()
                                               .async_domain("luisa.test.wfcap.dom_ev"));
                        } $else {
                            $suspend("od", coro_stage("luisa.test.wfcap.od").read("p", p).blocking_async()
                                               .async_domain("luisa.test.wfcap.dom_od"));
                        };
                        val = p + 3u;
                    };
                    if (use_spawn) {
                        $await { $async("wfcap_child") { body(); }; };
                    } else {
                        body();
                    }
                    out.write(tid, val);
                };
                CapCounts counts{};
                counts.expected_slots = cap_limit;
                WavefrontCoroSchedulerConfig cfg;
                cfg.thread_count = 16u;
                cfg.child_frame_capacity = 5u;
                cfg.execution_block_size = 32u;
                cfg.max_async_in_flight_batches = cap_limit;
                WavefrontCoroScheduler wf{device, coro, cfg};
                wf.register_extension_handler(
                    stream,
                    [&](WavefrontCoroExtensionPrepareContext &,
                        const WavefrontCoroExtensionStage &stage)
                        -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                        if (!stage.extension) { return nullptr; }
                        if (stage.extension->schema() == "luisa.test.wfcap.ev") {
                            return luisa::make_unique<CapProbe>(counts, 0u);
                        }
                        if (stage.extension->schema() == "luisa.test.wfcap.od") {
                            return luisa::make_unique<CapProbe>(counts, 1u);
                        }
                        return nullptr;
                    });
                std::vector<uint> got(N, 0u);
                stream << out_buf.copy_from(got.data()) << synchronize();
                stream << wf(out_buf).dispatch(N) << out_buf.copy_to(got.data()) << synchronize();
                expect(counts.peak == cap_limit);
                expect(counts.invalid_snapshots == 0u);
                expect(counts.collisions == 0u);
                expect(counts.submitted == counts.published);
                for (uint t = 0u; t < N; ++t) { expect(got[t] == 2u * (t + 10u) + 3u); }
            }
        }
    };

    "side_domain_async_fallback_multi_handler_wait_and_progress"_test = [&] {
        auto &device = dc.device;
        auto stream = device.create_stream();
        struct SideAsyncState {
            uint fallback_calls{0u};
            uint progress_calls{0u};
            uint waiting_progress_calls{0u};
            bool handler_a_unblocked{false};
        };

        struct SideAddAsyncHandler final : WavefrontCoroSchedulerExtensionHandler {
            SideAsyncState &state;
            bool decline_first;
            bool block_until_progress;
            uint delta;
            uint submit_calls{0u};
            Shader1D<ByteBuffer, Buffer<uint>, uint, uint> add_shader;
            luisa::vector<WavefrontCoroAsyncBatchTicket> pending;

            SideAddAsyncHandler(SideAsyncState &st, bool decline, bool block_prog, uint d,
                                WavefrontCoroExtensionPrepareContext &ctx,
                                const WavefrontCoroExtensionStage &stage) noexcept
                : state{st}, decline_first{decline}, block_until_progress{block_prog}, delta{d} {
                auto *desc = &ctx.frame_desc;
                auto *val = &stage.binding("p");
                auto fields = stage.dataflow->reconstruct_slots;
                auto writes = stage.dataflow->required_def.slots;
                Kernel1D k = [desc, val, d, fields, writes,
                              layout = ctx.frame_layout,
                              soa = ctx.global_memory_soa](
                                 ByteBufferVar storage, BufferUInt indices,
                                 UInt cap, UInt count) noexcept {
                    auto i = dispatch_x();
                    $if (i < count) {
                        auto slot = indices.read(i);
                        auto frame = CoroFrame::create(desc);
                        coro_frame_load_into(frame, storage, slot, cap, layout, soa,
                                             luisa::span{fields}, false, false);
                        val->write<uint>(frame, val->read<uint>(frame) + d);
                        coro_frame_store(storage, slot, cap, frame, layout, soa,
                                         luisa::span{writes}, false, false);
                    };
                };
                add_shader = ctx.device.compile(k);
            }
            [[nodiscard]] luisa::string_view name() const noexcept override { return "side-async-probe"; }
            [[nodiscard]] WavefrontCoroExtensionExecution execution() const noexcept override {
                return WavefrontCoroExtensionExecution::blocking_async;
            }
            [[nodiscard]] bool supports_command_list() const noexcept override { return true; }
            [[nodiscard]] BufferView<uint> dispatch_queue(const WavefrontCoroExtensionDispatchContext &ctx) noexcept override {
                ++state.fallback_calls;
                if (ctx.frame_count != 0u) {
                    auto cmd = add_shader(ctx.frame_buffer, ctx.frame_indices, ctx.frame_capacity, ctx.frame_count)
                                   .dispatch(ctx.frame_count);
                    if (ctx.command_list != nullptr) { (*ctx.command_list) << std::move(cmd); }
                    else { ctx.stream << std::move(cmd); }
                }
                return ctx.frame_indices;
            }
            [[nodiscard]] bool submit_async(const WavefrontCoroExtensionDispatchContext &ctx) noexcept override {
                ++submit_calls;
                if (decline_first && submit_calls == 1u) { return false; }
                pending.push_back(ctx.async_ticket);
                return true;
            }
            void on_async_scheduler_progress(const WavefrontCoroSchedulerSnapshot &,
                                             bool waiting_for_progress) noexcept override {
                ++state.progress_calls;
                if (waiting_for_progress) {
                    ++state.waiting_progress_calls;
                    state.handler_a_unblocked = true;
                }
            }
            [[nodiscard]] bool poll_async_ready(WavefrontCoroAsyncBatchTicket &) noexcept override {
                return false;
            }
            [[nodiscard]] bool wait_async_any(WavefrontCoroAsyncBatchTicket &tk) noexcept override {
                if (pending.empty()) { return false; }
                if (block_until_progress && !state.handler_a_unblocked) { return false; }
                tk = pending.front();
                return true;
            }
            void publish_async(const WavefrontCoroAsyncPublishContext &ctx) noexcept override {
                if (ctx.frame_count != 0u) {
                    ctx.command_list << add_shader(ctx.frame_buffer, ctx.frame_indices, ctx.frame_capacity, ctx.frame_count)
                                            .dispatch(ctx.frame_count);
                }
                if (!pending.empty() && pending.front() == ctx.async_ticket) {
                    pending.erase(pending.begin());
                }
            }
        };

        constexpr uint N = 32u;
        auto out_buf = device.create_buffer<uint>(N);
        Coroutine<void(Buffer<uint>)> coro = [](BufferUInt out) {
            UInt tid = dispatch_x();
            UInt res = 0u;
            $await {
                $async("side_worker") {
                    UInt p = tid;
                    $if ((tid & 1u) == 0u) {
                        $suspend("side_a", coro_stage("luisa.test.side.a")
                                               .read_write("p", p)
                                               .blocking_async()
                                               .async_domain("luisa.test.side.dom_a"));
                    } $else {
                        $suspend("side_b", coro_stage("luisa.test.side.b")
                                               .read_write("p", p)
                                               .blocking_async()
                                               .async_domain("luisa.test.side.dom_b"));
                    };
                    res = p;
                };
            };
            out.write(tid, res);
        };

        SideAsyncState st{};
        WavefrontCoroSchedulerConfig cfg;
        cfg.thread_count = 16u;
        cfg.child_frame_capacity = 8u;
        cfg.execution_block_size = 32u;
        cfg.max_async_in_flight_batches = 2u;
        WavefrontCoroScheduler<Buffer<uint>> wf{device, coro, cfg};
        wf.register_extension_handler(
            stream, [&](WavefrontCoroExtensionPrepareContext &ctx,
                        const WavefrontCoroExtensionStage &stage)
                        -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                if (!stage.extension) { return nullptr; }
                if (stage.extension->schema() == "luisa.test.side.a") {
                    return luisa::make_unique<SideAddAsyncHandler>(st, true, true, 5u, ctx, stage);
                }
                if (stage.extension->schema() == "luisa.test.side.b") {
                    return luisa::make_unique<SideAddAsyncHandler>(st, false, false, 9u, ctx, stage);
                }
                return nullptr;
            });

        luisa::vector<uint> got(N, 0u);
        stream << out_buf.copy_from(luisa::span{got}) << synchronize();
        stream << wf(out_buf).dispatch(N)
               << out_buf.copy_to(luisa::span{got})
               << synchronize();
        expect(st.fallback_calls > 0u)
            << "declined side submit_async must invoke synchronous dispatch_queue fallback";
        expect(st.progress_calls > 0u)
            << "side async handlers must receive on_async_scheduler_progress notifications";
        for (uint t = 0u; t < N; ++t) {
            const uint expected = (t & 1u) == 0u ? (t + 5u) : (t + 9u);
            expect(got[t] == expected);
        }
    };

    return luisa::test::coro_test::run_tests(argc, argv);
}
