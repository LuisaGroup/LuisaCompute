#include "ut/ut.hpp"
#include "coro_test_utils.h"

#include <algorithm>
#include <array>
#include <cstdlib>

#include <luisa/core/logging.h>
#include <luisa/dsl/coro_func.h>
#include <luisa/dsl/rtx/accel.h>
#include <luisa/dsl/rtx/ray.h>
#include <luisa/dsl/rtx/ray_query.h>
#include <luisa/dsl/sugar.h>
#include <luisa/coro/schedulers/state_machine.h>
#include <luisa/coro/schedulers/wavefront.h>
#include <luisa/coro/schedulers/persistent.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/rtx/accel.h>
#include <luisa/runtime/rtx/mesh.h>
#include <luisa/runtime/stream.h>
#include <luisa/xir/function.h>
#include <luisa/xir/translators/ast2xir.h>
#include <luisa/xir/translators/xir2ast.h>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::coro;
using namespace boost::ut;
using namespace boost::ut::literals;

struct CoroAggregateArgument {
    luisa::uint window_x;
    luisa::uint window_y;
    luisa::uint window_width;
    luisa::uint full_width;
    luisa::uint full_height;
    luisa::uint seed;
    luisa::uint sequence_size;
    luisa::uint max_bounces;
    luisa::uint min_bounces;
    luisa::uint max_diffuse_bounces;
    luisa::uint max_glossy_bounces;
    luisa::uint max_transmission_bounces;
    luisa::uint max_volume_bounces;
    luisa::uint transparent_min_bounces;
    luisa::uint transparent_max_bounces;
    luisa::uint max_path_steps;
    luisa::uint transparent_background;
    luisa::uint path_trace_enabled;
    luisa::uint path_trace_pixel_x;
    luisa::uint path_trace_pixel_y;
    luisa::uint path_trace_sample;
    float direct_clamp;
    float indirect_clamp;
    float filter_glossy;
    float light_inv_rr_threshold;
    float camera_horizontal_tangent;
    float camera_vertical_tangent;
    float camera_ortho_vertical_span;
    float camera_shift_x;
    float camera_shift_y;
    float camera_near;
    float camera_far;
    float camera_aperture_radius;
    float camera_focal_distance;
    float camera_aperture_ratio;
    float pass_alpha_threshold;
    luisa::float3 background;
    luisa::float4x4 camera_transform;
};

LUISA_STRUCT(
    CoroAggregateArgument,
    window_x,
    window_y,
    window_width,
    full_width,
    full_height,
    seed,
    sequence_size,
    max_bounces,
    min_bounces,
    max_diffuse_bounces,
    max_glossy_bounces,
    max_transmission_bounces,
    max_volume_bounces,
    transparent_min_bounces,
    transparent_max_bounces,
    max_path_steps,
    transparent_background,
    path_trace_enabled,
    path_trace_pixel_x,
    path_trace_pixel_y,
    path_trace_sample,
    direct_clamp,
    indirect_clamp,
    filter_glossy,
    light_inv_rr_threshold,
    camera_horizontal_tangent,
    camera_vertical_tangent,
    camera_ortho_vertical_span,
    camera_shift_x,
    camera_shift_y,
    camera_near,
    camera_far,
    camera_aperture_radius,
    camera_focal_distance,
    camera_aperture_ratio,
    pass_alpha_threshold,
    background,
    camera_transform) {};

void reg_coro_all_schedulers(luisa::test::coro_test::Options options) {

    auto expect_filled = [](luisa::span<const uint> host, uint base, luisa::string_view label) noexcept {
        auto ok = true;
        for (auto i = 0u; i < host.size(); i++) {
            auto expected = base + i;
            if (host[i] != expected) {
                LUISA_WARNING("{} mismatch at {}: got {}, expected {}",
                              label, i, host[i], expected);
                ok = false;
                break;
            }
        }
        expect(ok) << "all coroutine instances should write expected values";
    };

    // ══════════════════════════════════════════════════════════════════
    // 1-suspend coroutine — all 3 schedulers
    // ══════════════════════════════════════════════════════════════════

    "cross_1suspend_state_machine"_test = [options, expect_filled] {
        constexpr uint N = 256u;

        auto dc = luisa::test::coro_test::create_device(options);
        auto &device = dc.device;
        Stream stream = device.create_stream();
        auto output = device.create_buffer<uint>(N);

        auto coro = Coroutine<void(Buffer<uint>)>([](BufferUInt output) {
            auto tid = dispatch_x();
            $suspend("s1");
            output.write(tid, tid + 11u);
        });

        LUISA_INFO("1-suspend coroutine: sub_count={}", coro.subroutine_count());
        expect(coro.subroutine_count() >= 2u);
        expect(coro.graph().node_count() >= 2u);

        StateMachineCoroScheduler<Buffer<uint>> scheduler{device, coro};
        LUISA_INFO("StateMachineCoroScheduler: dispatching {} threads", N);
        stream << scheduler(output).dispatch(N);
        luisa::vector<uint> host(N);
        stream << output.copy_to(luisa::span{host}) << synchronize();
        LUISA_INFO("StateMachineCoroScheduler: dispatch complete");
        expect_filled(host, 11u, "cross_1suspend_state_machine");
    };

    "cross_1suspend_wavefront"_test = [options, expect_filled] {
        constexpr uint N = 64u;

        auto dc = luisa::test::coro_test::create_device(options);
        auto &device = dc.device;
        Stream stream = device.create_stream();
        auto output = device.create_buffer<uint>(N);

        auto coro = Coroutine<void(Buffer<uint>)>([](BufferUInt output) {
            auto tid = dispatch_x();
            $suspend("s1");
            output.write(tid, tid + 12u);
        });

        LUISA_INFO("1-suspend coroutine: sub_count={}", coro.subroutine_count());
        expect(coro.subroutine_count() >= 2u);
        expect(coro.graph().node_count() >= 2u);

        WavefrontCoroScheduler<Buffer<uint>> scheduler{device, coro};
        LUISA_INFO("WavefrontCoroScheduler: dispatching {} instances", N);
        stream << scheduler(output).dispatch(N);
        luisa::vector<uint> host(N);
        stream << output.copy_to(luisa::span{host}) << synchronize();
        LUISA_INFO("WavefrontCoroScheduler: dispatch complete");
        expect_filled(host, 12u, "cross_1suspend_wavefront");
    };

    "cross_1suspend_persistent"_test = [options, expect_filled] {
        constexpr uint N = 64u;

        auto dc = luisa::test::coro_test::create_device(options);
        auto &device = dc.device;
        Stream stream = device.create_stream();
        auto output = device.create_buffer<uint>(N);

        auto coro = Coroutine<void(Buffer<uint>)>([](BufferUInt output) {
            auto tid = dispatch_x();
            $suspend("s1");
            output.write(tid, tid + 13u);
        });

        LUISA_INFO("1-suspend coroutine: sub_count={}", coro.subroutine_count());
        expect(coro.subroutine_count() >= 2u);
        expect(coro.graph().node_count() >= 2u);

        PersistentThreadsCoroScheduler<Buffer<uint>> scheduler{
            device, coro,
            PersistentThreadsCoroSchedulerConfig{.thread_count = N, .block_size = N}};
        LUISA_INFO("PersistentThreadsCoroScheduler: dispatching {} logical instances", N);
        stream << scheduler(output).dispatch(N);
        luisa::vector<uint> host(N);
        stream << output.copy_to(luisa::span{host}) << synchronize();
        LUISA_INFO("PersistentThreadsCoroScheduler: dispatch complete");
        expect_filled(host, 13u, "cross_1suspend_persistent");
    };

    "projected_arguments_are_routed_in_all_schedulers"_test =
        [options, expect_filled] {
            constexpr uint N = 64u;
            constexpr uint entry_base = 101u;
            constexpr uint resume_base = 211u;

            auto dc = luisa::test::coro_test::create_device(options);
            auto &device = dc.device;
            auto stream = device.create_stream();
            auto entry_output = device.create_buffer<uint>(N);
            auto resume_output = device.create_buffer<uint>(N);
            auto *entry_output_capture = &entry_output;
            auto *resume_output_capture = &resume_output;
            auto coroutine = Coroutine<void(uint, uint)>{
                [entry_output_capture, resume_output_capture](
                    UInt before_base, UInt after_base) noexcept {
                    auto before = Expr<Buffer<uint>>{
                        *entry_output_capture};
                    auto after = Expr<Buffer<uint>>{
                        *resume_output_capture};
                    auto tid = dispatch_x();
                    before.write(tid, before_base + tid);
                    $suspend("between-projected-arguments");
                    after.write(tid, after_base + tid);
                }};
            auto lowered =
                luisa::compute::detail::compile_coroutine_pipeline(
                    coroutine.function_builder());
            auto *resume_node = lowered.graph.node_by_name(
                "between-projected-arguments");
            expect(resume_node != nullptr);
            auto source = coroutine.function();
            auto bound_count = [&](size_t continuation_index) noexcept {
                auto count = 0u;
                for (auto source_index :
                     lowered.subroutine_source_argument_indices[continuation_index]) {
                    count += !luisa::holds_alternative<
                        luisa::monostate>(
                        source.bound_arguments()[source_index]);
                }
                return count;
            };
            expect(lowered.subroutine_source_argument_indices[0u]
                       .size() == 2u);
            expect(lowered.subroutine_source_argument_indices[resume_node->index]
                       .size() == 2u);
            expect(bound_count(0u) == 1u)
                << "entry must capture only its own output resource";
            expect(bound_count(resume_node->index) == 1u)
                << "resume must capture only its own output resource";

            auto check = [&](luisa::string_view label) noexcept {
                luisa::vector<uint> entry_host(N);
                luisa::vector<uint> resume_host(N);
                stream << entry_output.copy_to(luisa::span{entry_host})
                       << resume_output.copy_to(luisa::span{resume_host})
                       << synchronize();
                expect_filled(entry_host, entry_base, label);
                expect_filled(resume_host, resume_base, label);
            };
            {
                StateMachineCoroScheduler<uint, uint>
                    scheduler{device, coroutine};
                stream << scheduler(entry_base, resume_base)
                    .dispatch(N);
                check("projected_arguments_state_machine");
            }
            {
                WavefrontCoroScheduler<uint, uint>
                    scheduler{device, coroutine};
                stream << scheduler(entry_base, resume_base)
                    .dispatch(N);
                check("projected_arguments_wavefront");
            }
            {
                PersistentThreadsCoroScheduler<uint, uint>
                    scheduler{
                        device, coroutine,
                        PersistentThreadsCoroSchedulerConfig{
                            .thread_count = N, .block_size = N}};
                stream << scheduler(entry_base, resume_base)
                    .dispatch(N);
                check("projected_arguments_persistent");
            }
        };

    "continuation_local_callable_resources_are_closed"_test =
        [options, expect_filled] {
            constexpr uint N = 64u;
            constexpr uint base = 307u;

            auto dc = luisa::test::coro_test::create_device(options);
            auto &device = dc.device;
            auto stream = device.create_stream();
            auto output = device.create_buffer<uint>(N);
            auto *output_capture = &output;
            Callable write_output = [output_capture](
                                        UInt index, UInt value) noexcept {
                Expr<Buffer<uint>>{*output_capture}.write(index, value);
            };
            auto coroutine = Coroutine<void(uint)>{
                [write_output](UInt value_base) noexcept {
                    const auto tid = dispatch_x();
                    $suspend("before-continuation-local-resource");
                    write_output(tid, value_base + tid);
                }};

            auto check = [&](luisa::string_view label) noexcept {
                luisa::vector<uint> host(N);
                stream << output.copy_to(luisa::span{host}) << synchronize();
                expect_filled(host, base, label);
            };
            {
                StateMachineCoroScheduler<uint> scheduler{device, coroutine};
                stream << scheduler(base).dispatch(N);
                check("continuation_local_resource_state_machine");
            }
            {
                WavefrontCoroScheduler<uint> scheduler{device, coroutine};
                stream << scheduler(base).dispatch(N);
                check("continuation_local_resource_wavefront");
            }
            {
                PersistentThreadsCoroScheduler<uint> scheduler{
                    device, coroutine,
                    PersistentThreadsCoroSchedulerConfig{
                        .thread_count = N, .block_size = N}};
                stream << scheduler(base).dispatch(N);
                check("continuation_local_resource_persistent");
            }
        };

    "continuation_local_builtins_are_implicit"_test =
        [options, expect_filled] {
            constexpr uint N = 32u;
            constexpr uint base = 401u;

            auto dc = luisa::test::coro_test::create_device(options);
            auto &device = dc.device;
            auto stream = device.create_stream();
            auto output = device.create_buffer<uint>(N);
            auto coroutine = Coroutine<void(Buffer<uint>, uint)>{
                [](BufferUInt result, UInt value_base) noexcept {
                    constexpr uint block_stride = 32u;
                    $suspend("before-continuation-local-builtins");
                    // block_id and thread_id are introduced only in the
                    // continuation. XIR-to-AST represents callable builtins as
                    // implicit arguments; neither belongs to the source
                    // coroutine argument projection.
                    const auto index = thread_x();
                    result.write(index,
                                 value_base + index +
                                     block_x() * block_stride);
                }};

            auto check = [&](luisa::string_view label) noexcept {
                luisa::vector<uint> host(N);
                stream << output.copy_to(luisa::span{host}) << synchronize();
                expect_filled(host, base, label);
            };
            {
                StateMachineCoroScheduler<Buffer<uint>, uint> scheduler{
                    device, coroutine};
                stream << scheduler(output, base).dispatch(N);
                check("continuation_local_builtins_state_machine");
            }
            {
                WavefrontCoroScheduler<Buffer<uint>, uint> scheduler{
                    device, coroutine};
                stream << scheduler(output, base).dispatch(N);
                check("continuation_local_builtins_wavefront");
            }
            {
                PersistentThreadsCoroScheduler<Buffer<uint>, uint> scheduler{
                    device, coroutine,
                    PersistentThreadsCoroSchedulerConfig{
                        .thread_count = N, .block_size = N}};
                stream << scheduler(output, base).dispatch(N);
                check("continuation_local_builtins_persistent");
            }
        };

    // ══════════════════════════════════════════════════════════════════
    // 3-suspend coroutine — all 3 schedulers
    // ══════════════════════════════════════════════════════════════════

    "cross_3suspend_state_machine"_test = [options, expect_filled] {
        constexpr uint N = 256u;

        auto dc = luisa::test::coro_test::create_device(options);
        auto &device = dc.device;
        Stream stream = device.create_stream();
        auto output = device.create_buffer<uint>(N);

        auto coro = Coroutine<void(Buffer<uint>)>([](BufferUInt output) {
            auto tid = dispatch_x();
            $suspend("a");
            $suspend("b");
            $suspend("c");
            output.write(tid, tid + 31u);
        });

        LUISA_INFO("3-suspend coroutine: sub_count={}", coro.subroutine_count());
        expect(coro.subroutine_count() >= 2u);
        expect(coro.graph().node_count() >= 2u);

        StateMachineCoroScheduler<Buffer<uint>> scheduler{device, coro};
        LUISA_INFO("StateMachineCoroScheduler: dispatching {} threads", N);
        stream << scheduler(output).dispatch(N);
        luisa::vector<uint> host(N);
        stream << output.copy_to(luisa::span{host}) << synchronize();
        LUISA_INFO("StateMachineCoroScheduler: dispatch complete");
        expect_filled(host, 31u, "cross_3suspend_state_machine");
    };

    "cross_3suspend_wavefront"_test = [options, expect_filled] {
        constexpr uint N = 64u;

        auto dc = luisa::test::coro_test::create_device(options);
        auto &device = dc.device;
        Stream stream = device.create_stream();
        auto output = device.create_buffer<uint>(N);

        auto coro = Coroutine<void(Buffer<uint>)>([](BufferUInt output) {
            auto tid = dispatch_x();
            $suspend("a");
            $suspend("b");
            $suspend("c");
            output.write(tid, tid + 32u);
        });

        LUISA_INFO("3-suspend coroutine: sub_count={}", coro.subroutine_count());
        expect(coro.subroutine_count() >= 2u);
        expect(coro.graph().node_count() >= 2u);

        WavefrontCoroScheduler<Buffer<uint>> scheduler{device, coro};
        LUISA_INFO("WavefrontCoroScheduler: dispatching {} instances", N);
        stream << scheduler(output).dispatch(N);
        luisa::vector<uint> host(N);
        stream << output.copy_to(luisa::span{host}) << synchronize();
        LUISA_INFO("WavefrontCoroScheduler: dispatch complete");
        expect_filled(host, 32u, "cross_3suspend_wavefront");
    };

    "cross_3suspend_persistent"_test = [options, expect_filled] {
        constexpr uint N = 64u;

        auto dc = luisa::test::coro_test::create_device(options);
        auto &device = dc.device;
        Stream stream = device.create_stream();
        auto output = device.create_buffer<uint>(N);

        auto coro = Coroutine<void(Buffer<uint>)>([](BufferUInt output) {
            auto tid = dispatch_x();
            $suspend("a");
            $suspend("b");
            $suspend("c");
            output.write(tid, tid + 33u);
        });

        LUISA_INFO("3-suspend coroutine: sub_count={}", coro.subroutine_count());
        expect(coro.subroutine_count() >= 2u);
        expect(coro.graph().node_count() >= 2u);

        PersistentThreadsCoroScheduler<Buffer<uint>> scheduler{
            device, coro,
            PersistentThreadsCoroSchedulerConfig{.thread_count = N, .block_size = N}};
        LUISA_INFO("PersistentThreadsCoroScheduler: dispatching {} logical instances", N);
        stream << scheduler(output).dispatch(N);
        luisa::vector<uint> host(N);
        stream << output.copy_to(luisa::span{host}) << synchronize();
        LUISA_INFO("PersistentThreadsCoroScheduler: dispatch complete");
        expect_filled(host, 33u, "cross_3suspend_persistent");
    };

    "ray_query_loop_is_normalized_before_coroutine_destructuring"_test =
        [options] {
            constexpr uint N = 32u;

            auto dc = luisa::test::coro_test::create_device(options);
            auto &device = dc.device;
            Stream stream = device.create_stream();
            auto output = device.create_buffer<uint>(N);

            constexpr std::array vertices{
                make_float3(-1.0f, -1.0f, 0.0f),
                make_float3(1.0f, -1.0f, 0.0f),
                make_float3(0.0f, 1.0f, 0.0f)};
            constexpr std::array triangles{
                Triangle{0u, 1u, 2u}};
            auto vertex_buffer =
                device.create_buffer<float3>(vertices.size());
            auto triangle_buffer =
                device.create_buffer<Triangle>(triangles.size());
            auto mesh =
                device.create_mesh(vertex_buffer, triangle_buffer);
            auto accel = device.create_accel();
            // Non-opaque geometry makes the surface callback observable.
            accel.emplace_back(
                mesh, make_float4x4(1.0f), 0xffu, false);

            auto coro = Coroutine<void(Buffer<uint>)>(
                [&accel](BufferUInt result) noexcept {
                    auto tid = dispatch_x();
                    $suspend("before-ray-query");
                    auto ray = make_ray(
                        make_float3(0.0f, 0.0f, 1.0f),
                        make_float3(0.0f, 0.0f, -1.0f));
                    UInt callback_count = 0u;
                    auto hit =
                        accel->traverse(ray, {})
                            .on_surface_candidate(
                                [&](SurfaceCandidate &candidate) noexcept {
                                    callback_count += 1u;
                                    candidate.commit();
                                })
                            .on_procedural_candidate(
                                [](ProceduralCandidate &) noexcept {})
                            .trace();
                    result.write(
                        tid,
                        callback_count +
                            select(0u, 10u, !hit->miss()));
                });

            expect(coro.subroutine_count() == 2u)
                << "ray-query lowering must preserve the suspend boundary";

            stream << vertex_buffer.copy_from(luisa::span{vertices})
                   << triangle_buffer.copy_from(luisa::span{triangles})
                   << mesh.build()
                   << accel.build()
                   << synchronize();

            auto clear_and_check =
                [&](auto &&dispatch, luisa::string_view label) {
                    luisa::vector<uint> zero(N);
                    stream << output.copy_from(luisa::span{zero});
                    dispatch();
                    luisa::vector<uint> host(N);
                    stream << output.copy_to(luisa::span{host})
                           << synchronize();
                    auto valid = true;
                    for (auto value : host) {
                        valid &= value == 11u;
                    }
                    expect(valid) << label;
                };

            StateMachineCoroScheduler<Buffer<uint>> state_machine{
                device, coro};
            clear_and_check(
                [&] { stream << state_machine(output).dispatch(N); },
                "ray query/state machine");

            WavefrontCoroScheduler<Buffer<uint>> wavefront{
                device, coro,
                WavefrontCoroSchedulerConfig{.thread_count = N}};
            clear_and_check(
                [&] { stream << wavefront(output).dispatch(N); },
                "ray query/wavefront");

            // The persistent scheduler cannot host a ray-tracing coroutine
            // on CUDA: with hardware ray tracing, OptiX runs ray generation
            // programs under a MIMD model that forbids the scheduler's
            // shared memory and block-wide barriers, and the software
            // fallback (LUISA_CUDA_FALLBACK_RTX=1) does not support ray
            // queries at all; the backend rejects both combinations at
            // codegen. dx/vk issue ray queries inline from ordinary compute
            // threads and are unaffected.
            // NOTE: this file does `using namespace boost::ut`, whose
            // expression-template operators hijack string_view/pointer
            // comparisons and `||`/`&&` (dropping short-circuit), so keep
            // the gate on member functions and built-in bool arithmetic.
            if (device.backend_name().compare("cuda") == 0) {
                LUISA_INFO("ray query/persistent: skipped on CUDA (OptiX "
                           "forbids shared memory and block-wide barriers; "
                           "the software fallback rejects ray queries)");
            } else {
                PersistentThreadsCoroScheduler<Buffer<uint>> persistent{
                    device, coro,
                    PersistentThreadsCoroSchedulerConfig{
                        .thread_count = N, .block_size = N}};
                clear_and_check(
                    [&] { stream << persistent(output).dispatch(N); },
                    "ray query/persistent");
            }
        };

    "dead_frontend_suspend_keeps_sparse_callable_token_pairing"_test = [options, expect_filled] {
        constexpr uint N = 64u;
        // FunctionBuilder assigns these tokens before XIR reachability
        // optimization. The first suspend is removed, but its token must not
        // be renumbered onto the surviving continuation.
        constexpr uint dead_token = 1u;
        constexpr uint live_token = 2u;

        auto dc = luisa::test::coro_test::create_device(options);
        auto &device = dc.device;
        Stream stream = device.create_stream();
        auto output = device.create_buffer<uint>(N);

        auto coro = Coroutine<void(Buffer<uint>)>([](BufferUInt output) {
            auto tid = dispatch_x();
            $if (Expr<bool>{false}) {
                $suspend("dead");
            };
            $suspend("live");
            output.write(tid, tid + 73u);
        });

        expect(coro.subroutine_count() == 2u)
            << "only entry and the live sparse-token continuation may be lowered";
        expect(coro.graph().node_count() == coro.subroutine_count());
        expect(coro.graph().node_by_token(dead_token) == nullptr)
            << "a suspend in unreachable control flow must have no graph node/callable";
        expect(coro.graph().node_by_token(live_token) != nullptr);
        expect(coro.trigger_token(0u) == 0u);
        expect(coro.trigger_token(1u) == live_token)
            << "the live callable must retain its sparse front-end token";

        auto clear_and_check = [&](auto &&dispatch, luisa::string_view label) {
            luisa::vector<uint> zero(N);
            stream << output.copy_from(luisa::span{zero});
            dispatch();
            luisa::vector<uint> host(N);
            stream << output.copy_to(luisa::span{host}) << synchronize();
            expect_filled(host, 73u, label);
        };

        StateMachineCoroScheduler<Buffer<uint>> state_machine{device, coro};
        clear_and_check(
            [&] { stream << state_machine(output).dispatch(N); },
            "dead_suspend_sparse_token_state_machine");

        WavefrontCoroScheduler<Buffer<uint>> wavefront{device, coro};
        clear_and_check(
            [&] { stream << wavefront(output).dispatch(N); },
            "dead_suspend_sparse_token_wavefront");

        PersistentThreadsCoroScheduler<Buffer<uint>> persistent{
            device, coro,
            PersistentThreadsCoroSchedulerConfig{
                .thread_count = N, .block_size = N}};
        clear_and_check(
            [&] { stream << persistent(output).dispatch(N); },
            "dead_suspend_sparse_token_persistent");
    };

    "all_dead_suspends_lower_to_entry_only_coroutine"_test = [options, expect_filled] {
        constexpr uint N = 64u;
        constexpr uint dead_token = 37u;

        auto dc = luisa::test::coro_test::create_device(options);
        auto &device = dc.device;
        Stream stream = device.create_stream();
        auto output = device.create_buffer<uint>(N);

        auto coro = Coroutine<void(Buffer<uint>)>([](BufferUInt output) {
            auto tid = dispatch_x();
            $if (Expr<bool>{false}) {
                $suspend(dead_token, "dead-only");
            };
            output.write(tid, tid + 83u);
        });

        expect(coro.subroutine_count() == 1u)
            << "an optimized suspend set T_live = empty must retain exactly the entry callable";
        expect(coro.graph().node_count() == 1u);
        expect(coro.graph().node(0u).token == 0u);
        expect(coro.graph().node_by_token(dead_token) == nullptr);
        expect(coro.trigger_token(0u) == 0u);

        auto clear_and_check = [&](auto &&dispatch, luisa::string_view label) {
            luisa::vector<uint> zero(N);
            stream << output.copy_from(luisa::span{zero});
            dispatch();
            luisa::vector<uint> host(N);
            stream << output.copy_to(luisa::span{host}) << synchronize();
            expect_filled(host, 83u, label);
        };

        StateMachineCoroScheduler<Buffer<uint>> state_machine{device, coro};
        clear_and_check(
            [&] { stream << state_machine(output).dispatch(N); },
            "all_dead_suspend_state_machine");

        WavefrontCoroScheduler<Buffer<uint>> wavefront{device, coro};
        clear_and_check(
            [&] { stream << wavefront(output).dispatch(N); },
            "all_dead_suspend_wavefront");

        PersistentThreadsCoroScheduler<Buffer<uint>> persistent{
            device, coro,
            PersistentThreadsCoroSchedulerConfig{
                .thread_count = N, .block_size = N}};
        clear_and_check(
            [&] { stream << persistent(output).dispatch(N); },
            "all_dead_suspend_persistent");
    };

    "zero_frontend_suspends_lower_to_entry_only_coroutine"_test = [options, expect_filled] {
        constexpr uint N = 64u;

        auto dc = luisa::test::coro_test::create_device(options);
        auto &device = dc.device;
        Stream stream = device.create_stream();
        auto output = device.create_buffer<uint>(N);

        auto coro = Coroutine<void(Buffer<uint>)>([](BufferUInt output) {
            auto tid = dispatch_x();
            output.write(tid, tid + 89u);
        });

        expect(coro.subroutine_count() == 1u)
            << "T_front = empty must retain exactly the root entry callable";
        expect(coro.graph().node_count() == 1u);
        expect(coro.graph().node(0u).token == 0u);
        expect(coro.trigger_token(0u) == 0u);

        auto clear_and_check = [&](auto &&dispatch, luisa::string_view label) {
            luisa::vector<uint> zero(N);
            stream << output.copy_from(luisa::span{zero});
            dispatch();
            luisa::vector<uint> host(N);
            stream << output.copy_to(luisa::span{host}) << synchronize();
            expect_filled(host, 89u, label);
        };

        StateMachineCoroScheduler<Buffer<uint>> state_machine{device, coro};
        clear_and_check(
            [&] { stream << state_machine(output).dispatch(N); },
            "zero_frontend_suspend_state_machine");

        WavefrontCoroScheduler<Buffer<uint>> wavefront{device, coro};
        clear_and_check(
            [&] { stream << wavefront(output).dispatch(N); },
            "zero_frontend_suspend_wavefront");

        PersistentThreadsCoroScheduler<Buffer<uint>> persistent{
            device, coro,
            PersistentThreadsCoroSchedulerConfig{
                .thread_count = N, .block_size = N}};
        clear_and_check(
            [&] { stream << persistent(output).dispatch(N); },
            "zero_frontend_suspend_persistent");
    };

    "dead_suspend_before_nested_loop_header_preserves_sparse_cutpoints"_test =
        [options, expect_filled] {
            constexpr uint N = 64u;
            constexpr uint sample_count = 4u;
            constexpr uint dead_token = 1u;
            constexpr uint sample_token = 2u;
            constexpr uint bounce_token = 3u;
            // Per sample: (10 * sample + 1) + sum(1, 2, 3).
            constexpr uint expected_increment = 88u;

            auto dc = luisa::test::coro_test::create_device(options);
            auto &device = dc.device;
            Stream stream = device.create_stream();
            auto output = device.create_buffer<uint>(N);

            auto coro = Coroutine<void(Buffer<uint>, uint)>(
                [](BufferUInt output, UInt samples) noexcept {
                    auto tid = dispatch_x();
                    UInt total = tid;
                    // This consumes a front-end token, but is removed before
                    // scope distillation and callable materialization.
                    $if (Expr<bool>{false}) {
                        $suspend("dead-before-sample-loop");
                    };
                    $for (sample, samples) {
                        // A loop-header suspension turns every dynamic sample
                        // iteration into a scheduler cycle. Its back-edge must
                        // target this sparse token, not the eliminated token.
                        $suspend("sample-loop-header");
                        total += sample * 10u + 1u;
                        $for (bounce, 3u) {
                            $suspend("bounce-loop-body");
                            total += bounce + 1u;
                        };
                    };
                    output.write(tid, total);
                });

            expect(coro.subroutine_count() == 3u)
                << "only entry and the two reachable loop cutpoints may be lowered";
            expect(coro.graph().node_count() == coro.subroutine_count());
            expect(coro.graph().node_by_token(dead_token) == nullptr)
                << "the optimized-away front-end token must not acquire a callable";
            auto sample_node = coro.graph().node_by_name("sample-loop-header");
            auto bounce_node = coro.graph().node_by_name("bounce-loop-body");
            expect(sample_node != nullptr && sample_node->token == sample_token);
            expect(bounce_node != nullptr && bounce_node->token == bounce_token);
            expect(coro.trigger_token(0u) == 0u);
            expect(coro.trigger_token(1u) == sample_token);
            expect(coro.trigger_token(2u) == bounce_token);

            auto clear_and_check = [&](auto &&dispatch, luisa::string_view label) {
                luisa::vector<uint> zero(N);
                stream << output.copy_from(luisa::span{zero});
                dispatch();
                luisa::vector<uint> host(N);
                stream << output.copy_to(luisa::span{host}) << synchronize();
                expect_filled(host, expected_increment, label);
            };

            StateMachineCoroScheduler<Buffer<uint>, uint> state_machine{
                device, coro};
            clear_and_check(
                [&] { stream << state_machine(output, sample_count).dispatch(N); },
                "nested_loop_sparse_token_state_machine");

            WavefrontCoroScheduler<Buffer<uint>, uint> wavefront{device, coro};
            clear_and_check(
                [&] { stream << wavefront(output, sample_count).dispatch(N); },
                "nested_loop_sparse_token_wavefront");

            PersistentThreadsCoroScheduler<Buffer<uint>, uint> persistent{
                device, coro,
                PersistentThreadsCoroSchedulerConfig{
                    .thread_count = N, .block_size = N}};
            clear_and_check(
                [&] { stream << persistent(output, sample_count).dispatch(N); },
                "nested_loop_sparse_token_persistent");
        };

    "aggregate_argument_is_identical_in_wavefront_continuations"_test =
        [options] {
            constexpr uint N = 64u;
            auto dc = luisa::test::coro_test::create_device(options);
            auto &device = dc.device;
            auto stream = device.create_stream();
            auto output = device.create_buffer<float4>(N);

            auto coroutine =
                Coroutine<void(Buffer<float4>, CoroAggregateArgument)>(
                    [](BufferFloat4 output,
                       Var<CoroAggregateArgument> parameters) noexcept {
                        auto tid = dispatch_x();
                        $suspend("before-aggregate-argument-read");
                        output.write(
                            tid,
                            make_float4(
                                parameters.background *
                                    parameters.direct_clamp,
                                cast<float>(parameters.sequence_size) +
                                    cast<float>(parameters.max_path_steps) +
                                    parameters.indirect_clamp +
                                    cast<float>(tid)));
                    });
            WavefrontCoroScheduler<
                Buffer<float4>, CoroAggregateArgument>
                scheduler{device, coroutine};
            constexpr CoroAggregateArgument parameters{
                .sequence_size = 257u,
                .max_path_steps = 4096u,
                .direct_clamp = 3.5f,
                .indirect_clamp = 7.25f,
                .background = float3{0.25f, 0.5f, 0.75f}};
            stream << scheduler(output, parameters).dispatch(N);

            luisa::vector<float4> host(N);
            stream << output.copy_to(luisa::span{host}) << synchronize();
            auto ok = true;
            for (auto i = 0u; i < N; ++i) {
                auto expected = float4{
                    0.875f, 1.75f, 2.625f,
                    4360.25f + static_cast<float>(i)};
                if (any(host[i] != expected)) {
                    LUISA_WARNING(
                        "aggregate continuation argument mismatch at {}: "
                        "got {}, expected {}",
                        i, host[i], expected);
                    ok = false;
                    break;
                }
            }
            expect(ok)
                << "wavefront continuation must receive the exact aggregate argument";
        };

    "ssa_float3_frame_partition_is_exact_in_all_schedulers"_test =
        [options] {
            constexpr uint N = 64u;
            auto dc = luisa::test::coro_test::create_device(options);
            auto &device = dc.device;
            auto stream = device.create_stream();
            auto input = device.create_buffer<float3>(N);
            auto output = device.create_buffer<float3>(N);

            luisa::vector<float3> source(N);
            for (auto i = 0u; i < N; ++i) {
                source[i] = float3{
                    static_cast<float>(i),
                    static_cast<float>(i + 100u),
                    static_cast<float>(i + 200u)};
            }
            stream << input.copy_from(luisa::span{source})
                   << synchronize();

            auto coroutine = Coroutine<
                void(Buffer<float3>, Buffer<float3>)>(
                [](BufferFloat3 input, BufferFloat3 output) noexcept {
                    auto tid = dispatch_x();
                    auto carried = input.read(tid);
                    $suspend("after-float3-read");
                    output.write(
                        tid, carried + make_float3(1.0f, 2.0f, 3.0f));
                });

            // Seven uint scheduler fields plus three scalar payload fields.
            // Keeping the ABI-padded float3 whole would require 48 bytes.
            expect(coroutine.frame().frame_type()->size() == 40u);

            auto clear_and_check =
                [&](auto &&dispatch, luisa::string_view label) noexcept {
                    luisa::vector<float3> zero(N);
                    stream << output.copy_from(luisa::span{zero});
                    dispatch();
                    luisa::vector<float3> host(N);
                    stream << output.copy_to(luisa::span{host})
                           << synchronize();
                    auto ok = true;
                    for (auto i = 0u; i < N; ++i) {
                        auto expected =
                            source[i] + float3{1.0f, 2.0f, 3.0f};
                        if (any(host[i] != expected)) {
                            LUISA_WARNING(
                                "{} mismatch at {}: got {}, expected {}",
                                label, i, host[i], expected);
                            ok = false;
                            break;
                        }
                    }
                    expect(ok) << label;
                };

            StateMachineCoroScheduler<
                Buffer<float3>, Buffer<float3>>
                state_machine{device, coroutine};
            clear_and_check(
                [&] {
                    stream << state_machine(input, output).dispatch(N);
                },
                "ssa_float3_state_machine");

            WavefrontCoroScheduler<
                Buffer<float3>, Buffer<float3>>
                wavefront{device, coroutine};
            clear_and_check(
                [&] { stream << wavefront(input, output).dispatch(N); },
                "ssa_float3_wavefront");

            PersistentThreadsCoroScheduler<
                Buffer<float3>, Buffer<float3>>
                persistent{
                    device, coroutine,
                    PersistentThreadsCoroSchedulerConfig{
                        .thread_count = N, .block_size = N}};
            clear_and_check(
                [&] { stream << persistent(input, output).dispatch(N); },
                "ssa_float3_persistent");
        };

    "packed_boolean_rmw_preserves_dormant_bits_in_all_schedulers"_test =
        [options] {
            constexpr uint N = 64u;
            auto dc = luisa::test::coro_test::create_device(options);
            auto &device = dc.device;
            auto stream = device.create_stream();
            auto input = device.create_buffer<uint>(N * 2u);
            auto output = device.create_buffer<uint>(N);

            luisa::vector<uint> source(N * 2u);
            for (auto i = 0u; i < N; ++i) {
                source[i] = i & 1u;
                source[N + i] = (i & 2u) != 0u ? 2u : 0u;
            }
            stream << input.copy_from(luisa::span{source})
                   << synchronize();

            auto coroutine = Coroutine<
                void(Buffer<uint>, Buffer<uint>)>(
                [](BufferUInt input, BufferUInt output) noexcept {
                    auto tid = dispatch_x();
                    auto first = (input.read(tid) & 1u) != 0u;
                    $suspend("remember-first-bit");
                    auto second =
                        (input.read(dispatch_size_x() + tid) & 2u) != 0u;
                    $suspend("add-second-bit");
                    output.write(
                        tid,
                        ite(first, 1u, 0u) |
                            ite(second, 2u, 0u));
                });

            // Both logical booleans coexist at the second transition but
            // occupy distinct bits of one physical uint frame word.
            expect(coroutine.frame().frame_type()->size() == 32u);
            auto *partial_update_node =
                coroutine.graph().node_by_name("remember-first-bit");
            expect(partial_update_node != nullptr);
            if (partial_update_node != nullptr) {
                auto packed_word_field =
                    CoroFrameDesc::reserved_field_count;
                expect(std::find(
                           partial_update_node->input_fields.begin(),
                           partial_update_node->input_fields.end(),
                           packed_word_field) !=
                       partial_update_node->input_fields.end())
                    << "partial packed-word update must load pass-through bits";
            }

            auto clear_and_check =
                [&](auto &&dispatch, luisa::string_view label) noexcept {
                    luisa::vector<uint> zero(N);
                    stream << output.copy_from(luisa::span{zero});
                    dispatch();
                    luisa::vector<uint> host(N);
                    stream << output.copy_to(luisa::span{host})
                           << synchronize();
                    auto ok = true;
                    for (auto i = 0u; i < N; ++i) {
                        auto expected = source[i] | source[N + i];
                        if (host[i] != expected) {
                            LUISA_WARNING(
                                "{} mismatch at {}: got {}, expected {}",
                                label, i, host[i], expected);
                            ok = false;
                            break;
                        }
                    }
                    expect(ok) << label;
                };

            StateMachineCoroScheduler<
                Buffer<uint>, Buffer<uint>>
                state_machine{device, coroutine};
            clear_and_check(
                [&] {
                    stream << state_machine(input, output).dispatch(N);
                },
                "packed_bool_state_machine");

            WavefrontCoroScheduler<
                Buffer<uint>, Buffer<uint>>
                wavefront{device, coroutine};
            clear_and_check(
                [&] { stream << wavefront(input, output).dispatch(N); },
                "packed_bool_wavefront");

            PersistentThreadsCoroScheduler<
                Buffer<uint>, Buffer<uint>>
                persistent{
                    device, coroutine,
                    PersistentThreadsCoroSchedulerConfig{
                        .thread_count = N, .block_size = N}};
            clear_and_check(
                [&] { stream << persistent(input, output).dispatch(N); },
                "packed_bool_persistent");
        };

    "outlined_disjoint_mixed_capture_matches_inline_frame"_test = [] {
        auto inline_coroutine = Coroutine<void(Buffer<uint>, uint)>{
            [](BufferUInt output, UInt seed) noexcept {
                UInt4 read_state = make_uint4(
                    seed + 1u, seed + 2u, seed + 3u, seed + 4u);
                $suspend("before-inline-mixed-capture");
                UInt written_state = 0u;
                written_state = (read_state.x + read_state.y +
                                 read_state.z + read_state.w);
                output.write(dispatch_x(), written_state);
            }};
        auto outlined_coroutine = Coroutine<void(Buffer<uint>, uint)>{
            [](BufferUInt output, UInt seed) noexcept {
                UInt4 read_state = make_uint4(
                    seed + 1u, seed + 2u, seed + 3u, seed + 4u);
                $suspend("before-outlined-mixed-capture");
                UInt written_state = 0u;
                $outline_with_name("coro-disjoint-mixed-capture") {
                    written_state = (read_state.x + read_state.y +
                                     read_state.z + read_state.w);
                };
                output.write(dispatch_x(), written_state);
            }};

        expect(outlined_coroutine.frame().field_count() <=
               inline_coroutine.frame().field_count())
            << "an alias-safe read-only outlined capture must remain "
               "rematerializable instead of entering the coroutine frame";
        expect(outlined_coroutine.frame().total_size() <=
               inline_coroutine.frame().total_size())
            << "an ordinary callable boundary must not enlarge the frame "
               "payload for an otherwise identical continuation";

        auto lowered =
            luisa::compute::detail::compile_coroutine_pipeline(
                outlined_coroutine.function_builder());
        size_t outlined_dependency_count = 0u;
        bool has_readonly_value_capture = false;
        bool has_writable_reference_capture = false;
        for (auto &&subroutine : lowered.subroutines) {
            for (auto &&dependency : subroutine->custom_callables()) {
                if (dependency->name() !=
                    "coro_disjoint_mixed_capture") {
                    continue;
                }
                outlined_dependency_count++;
                for (auto argument : dependency->arguments()) {
                    if (argument.type() == Type::of<uint4>()) {
                        has_readonly_value_capture |=
                            !argument.is_reference();
                    } else if (argument.type() == Type::of<uint>()) {
                        has_writable_reference_capture |=
                            argument.is_reference();
                    }
                }
            }
        }
        expect(outlined_dependency_count == 1u)
            << "the continuation must retain exactly one named outline "
               "dependency";
        expect(has_readonly_value_capture)
            << "the alias-safe read-only uint4 capture must cross the "
               "callable ABI by value";
        expect(has_writable_reference_capture)
            << "the mutated uint capture must remain a reference argument";
    };

    "coroutine_lowering_preserves_nested_outlines"_test = [] {
        auto coroutine = Coroutine<void(Buffer<uint>, uint)>{
            [](BufferUInt output, UInt seed) noexcept {
                UInt state = seed;
                $suspend("before-nested-outlines");
                $outline_with_name("coro-nested-outer") {
                    UInt intermediate = state + 3u;
                    $outline_with_name("coro-nested-inner") {
                        intermediate *= 5u;
                        state += intermediate;
                    };
                };
                output.write(dispatch_x(), state);
            }};

        auto lowered =
            luisa::compute::detail::compile_coroutine_pipeline(
                coroutine.function_builder());
        luisa::unordered_set<const void *> visited;
        size_t outer_count = 0u;
        size_t inner_count = 0u;
        auto visit = [&](auto &&self, const auto *callable) noexcept -> void {
            if (!visited.emplace(callable).second) { return; }
            outer_count += callable->name() == "coro_nested_outer";
            inner_count += callable->name() == "coro_nested_inner";
            for (auto &&dependency : callable->custom_callables()) {
                self(self, dependency.get());
            }
        };
        for (auto &&subroutine : lowered.subroutines) {
            visit(visit, subroutine.get());
        }
        expect(outer_count == 1u)
            << "coroutine lowering must retain the outer callable boundary";
        expect(inner_count == 1u)
            << "coroutine lowering must retain nested callable boundaries";
    };

    "coroutine_lowering_preserves_structured_helper_identity"_test = [] {
        // An ordinary helper is a dependency of the coroutine, not a member of
        // its state machine. Coroutine CFG passes must therefore leave the
        // helper's structured AST identity unchanged. This is important for
        // large shader graphs: a whole-module destructure/restructure makes
        // compilation scale with dependency size even though the helper does
        // not participate in coroutine scheduling.
        constexpr auto helper_name =
            "coro-structured-helper-preservation-oracle";
        Callable<uint(uint)> structured_helper = [](UInt x) noexcept {
            UInt result = x * 3u + 1u;
            $switch (x % 3u) {
                $case (0u) { result += 5u; };
                $case (1u) { result ^= 9u; };
                $default { result += 17u; };
            };
            $for (i, 4u) {
                $if (((x + i) & 1u) != 0u) {
                    result += i + 2u;
                }
                $else {
                    result ^= i + 3u;
                };
            };
            return result;
        };
        structured_helper.set_name(helper_name);

        // XIR-to-AST translation has its own canonical representation, so the
        // oracle must cross the same translation boundary as a lowered
        // continuation. Comparing against the original DSL AST hash would
        // conflate that canonicalization with coroutine CFG mutation.
        auto oracle_module = xir::ast_to_xir_translate(
            structured_helper.function(), {});
        const xir::FunctionDefinition *oracle_definition = nullptr;
        for (auto *function : oracle_module->function_list()) {
            if (function->isa<xir::CallableFunction>() &&
                function->definition() != nullptr) {
                oracle_definition = function->definition();
                break;
            }
        }
        expect(oracle_definition != nullptr);
        auto oracle_ast = xir::xir_to_ast_translate(
            *oracle_definition, {});
        expect(oracle_ast != nullptr);
        auto canonical_helper_hash = oracle_ast->hash();

#ifdef _WIN32
        _putenv_s("LUISA_CORO_VERIFY_PASS_DOMAIN", "1");
#else
        setenv("LUISA_CORO_VERIFY_PASS_DOMAIN", "1", 1);
#endif
        auto coroutine = Coroutine<void(Buffer<uint>)>(
            [&structured_helper](BufferUInt output) noexcept {
                auto tid = dispatch_x();
                $suspend("before-structured-helper");
                output.write(tid, structured_helper(tid));
            });
        auto lowered = luisa::compute::detail::compile_coroutine_pipeline(
            coroutine.function_builder());
#ifdef _WIN32
        _putenv_s("LUISA_CORO_VERIFY_PASS_DOMAIN", "");
#else
        unsetenv("LUISA_CORO_VERIFY_PASS_DOMAIN");
#endif

        expect(lowered.boundary_verifier_count == 2u)
            << "the complete coroutine transaction must verify only its input and output";
        expect(lowered.nested_pass_boundary_verifier_count == 0u)
            << "composed passes must not repeat full-XIR boundary verification";

#ifdef _WIN32
        _putenv_s("LUISA_XIR_VERIFY_INTERMEDIATE", "1");
#else
        setenv("LUISA_XIR_VERIFY_INTERMEDIATE", "1", 1);
#endif
        auto diagnostic_lowered =
            luisa::compute::detail::compile_coroutine_pipeline(
                coroutine.function_builder());
#ifdef _WIN32
        _putenv_s("LUISA_XIR_VERIFY_INTERMEDIATE", "");
#else
        unsetenv("LUISA_XIR_VERIFY_INTERMEDIATE");
#endif
        expect(diagnostic_lowered.boundary_verifier_count == 2u);
        expect(diagnostic_lowered.nested_pass_boundary_verifier_count > 0u)
            << "the explicit diagnostic environment flag must restore nested pass boundaries";

        size_t dependency_count = 0u;
        size_t canonical_dependency_count = 0u;
        for (auto &&subroutine : lowered.subroutines) {
            for (auto &&dependency : subroutine->custom_callables()) {
                dependency_count++;
                canonical_dependency_count +=
                    dependency->hash() == canonical_helper_hash;
            }
        }
        expect(dependency_count == 1u)
            << "the live continuation must retain its structured helper dependency";
        expect(canonical_dependency_count == dependency_count)
            << "coroutine-only CFG passes must preserve the canonical form of every ordinary helper";
    };
}

int main(int argc, char *argv[]) {
    auto options = luisa::test::coro_test::parse_options(argc, argv);
    reg_coro_all_schedulers(options);
    return luisa::test::coro_test::run_tests(argc, argv);
}
