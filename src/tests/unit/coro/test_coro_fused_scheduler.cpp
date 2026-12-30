// FusedCoroScheduler unit tests:
//   1. Zero-cut 1-shader invariant & 4-scheduler parity (StateMachine / PersistentThreads / Fused / Wavefront)
//   2. Resident fast path (0 spills when 0 lanes miss) & selective blocking_async + deferred + filtered_advance cut
//   3. Child-domain OOC cut with shared_read omission, small child pool recycling, and mixed cut/register $await
//   4. before_resume handler & parallel shader compilation parity with WavefrontCoroScheduler
#include "ut/ut.hpp"
#include "coro_test_utils.h"
#include "coro_test_env.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include <luisa/luisa-compute.h>
#include <luisa/coro/schedulers/detail/queue_layout.h>
#include <luisa/coro/schedulers/fused.h>
#include <luisa/coro/schedulers/graph_wavefront.h>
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

namespace {

struct AsyncOpStats {
    uint submit_visits{0u};
    uint publish_visits{0u};
    uint filter_visits{0u};
    uint pending_batches{0u};
    uint peak_batches{0u};
};

class DeferredFilteredAsyncAddHandler final : public WavefrontCoroSchedulerExtensionHandler {
    luisa::string _name;
    uint _delta;
    bool _use_filter;
    uint _max_batches;
    uint _poll_delay;
    std::shared_ptr<AsyncOpStats> _stats;
    Shader1D<ByteBuffer, Buffer<uint>, uint, uint> _add_shader;
    Shader1D<Buffer<uint>, uint, uint> _filter_shader;
    uint _filter_round{0u};
    struct Pending {
        WavefrontCoroAsyncBatchTicket ticket{};
        uint polls_remaining{0u};
    };
    luisa::vector<Pending> _pending;

public:
    DeferredFilteredAsyncAddHandler(luisa::string name, uint delta, bool use_filter,
                                    WavefrontCoroExtensionPrepareContext &ctx,
                                    const WavefrontCoroExtensionStage &stage,
                                    std::shared_ptr<AsyncOpStats> stats, uint max_batches = 2u, uint poll_delay = 1u)
        : _name{std::move(name)}, _delta{delta}, _use_filter{use_filter},
          _max_batches{max_batches}, _poll_delay{poll_delay}, _stats{std::move(stats)} {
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
        _add_shader = ctx.device.compile(k);

        if (_use_filter) {
            Kernel1D fk = [](BufferUInt flags, UInt count, UInt ready_all) {
                auto x = dispatch_x();
                $if (x >= count) { $return(); };
                flags.write(x, select(ite((x & 1u) == 0u, 1u, 0u), 1u, ready_all != 0u));
            };
            _filter_shader = ctx.device.compile(fk);
        }
    }

    [[nodiscard]] luisa::string_view name() const noexcept override { return _name; }
    [[nodiscard]] WavefrontCoroExtensionExecution execution() const noexcept override {
        return WavefrontCoroExtensionExecution::blocking_async;
    }
    [[nodiscard]] bool defer_while_other_queues_nonempty() const noexcept override {
        return true;
    }
    [[nodiscard]] bool supports_command_list() const noexcept override { return true; }
    [[nodiscard]] uint max_async_in_flight_batches() const noexcept override { return _max_batches; }
    [[nodiscard]] bool supports_filtered_advance() const noexcept override { return _use_filter; }

    [[nodiscard]] bool submit_async(const WavefrontCoroExtensionDispatchContext &ctx) noexcept override {
        _stats->submit_visits += ctx.frame_count;
        ++_stats->pending_batches;
        _stats->peak_batches = std::max(_stats->peak_batches, _stats->pending_batches);
        _pending.push_back(Pending{.ticket = ctx.async_ticket, .polls_remaining = _poll_delay});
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
        --_stats->pending_batches;
        ctx.command_list << _add_shader(ctx.frame_buffer, ctx.frame_indices,
                                        ctx.frame_capacity, ctx.frame_count)
                                .dispatch(ctx.frame_count);
    }
    void encode_advance_filter(const WavefrontCoroAdvanceFilterContext &ctx) noexcept override {
        _stats->filter_visits += ctx.frame_count;
        const uint ready_all = _filter_round > 0u ? 1u : 0u;
        ++_filter_round;
        ctx.command_list << _filter_shader(ctx.ready_flags, ctx.frame_count, ready_all)
                                .dispatch(ctx.frame_count);
    }
};

class BeforeResumeObserveHandler final : public WavefrontCoroSchedulerExtensionHandler {
    std::shared_ptr<uint> _visits;

public:
    explicit BeforeResumeObserveHandler(std::shared_ptr<uint> visits)
        : _visits{std::move(visits)} {}
    [[nodiscard]] luisa::string_view name() const noexcept override {
        return "fused-before-resume-observer";
    }
    [[nodiscard]] WavefrontCoroExtensionExecution execution() const noexcept override {
        return WavefrontCoroExtensionExecution::before_resume;
    }
    [[nodiscard]] bool supports_command_list() const noexcept override { return true; }
    void dispatch(const WavefrontCoroExtensionDispatchContext &ctx) noexcept override {
        *_visits += ctx.frame_count;
    }
};

}// namespace

int main(int argc, char *argv[]) {
    auto options = luisa::test::coro_test::parse_options(argc, argv);
    auto dc = luisa::test::coro_test::create_device(options);
    auto &device = dc.device;
    auto stream = device.create_stream();

    "fused_zero_cut_one_shader_and_4scheduler_parity"_test = [&] {
        constexpr uint N = 256u;
        auto out_buf = device.create_buffer<uint>(N);
        auto det_buf = device.create_buffer<uint>(N);

        Coroutine<void(Buffer<uint>, Buffer<uint>)> coro =
            [](BufferUInt out, BufferUInt det) {
                UInt tid = dispatch_id().x;
                UInt acc = tid * 3u + 1u;
                $suspend("pre_loop");
                $for (k, 0u, 3u) {
                    $suspend("loop_step");
                    UInt base = acc + k * 7u;
                    UInt r0 = 0u;
                    UInt r1 = 0u;
                    $await {
                        $async("stolen") {
                            $suspend("stolen_mid");
                            r0 = base + 11u;
                        };
                        $async("sibling") {
                            $suspend("sib_mid");
                            r1 = base * 2u + 5u;
                        };
                    };
                    acc = r0 + r1;
                };
                $await {
                    $async("buffer_tail") {
                        $suspend("buffer_mid");
                        det.write(dispatch_id().x, acc + 42u);
                    };
                };
                out.write(tid, acc);
            };

        auto run_sched = [&](auto &sched) {
            std::vector<uint> got_out(N, 0u);
            std::vector<uint> got_det(N, 0u);
            stream << out_buf.copy_from(got_out.data())
                   << det_buf.copy_from(got_det.data())
                   << synchronize();
            stream << sched(out_buf, det_buf).dispatch(N)
                   << out_buf.copy_to(got_out.data())
                   << det_buf.copy_to(got_det.data())
                   << synchronize();
            return std::pair{got_out, got_det};
        };

        StateMachineCoroScheduler sm{device, coro};
        PersistentThreadsCoroScheduler pt{
            device, coro,
            PersistentThreadsCoroSchedulerConfig{.thread_count = N, .block_size = 64u}};
        FusedCoroScheduler fused{
            device, coro,
            FusedCoroSchedulerConfig{.thread_count = 64u, .report_stats = true}};
        WavefrontCoroScheduler wf{
            device, coro,
            WavefrontCoroSchedulerConfig{
                .thread_count = 64u,
                .execution_block_size = 64u,
                .child_frame_capacity = 32u}};

        expect(!fused.uses_cut_runtime());
        expect(fused.compiled_shader_count() == 1u);

        auto [sm_out, sm_det] = run_sched(sm);
        auto [pt_out, pt_det] = run_sched(pt);
        auto [fu_out, fu_det] = run_sched(fused);
        auto [wf_out, wf_det] = run_sched(wf);

        expect(fused.last_dispatch_stats().used_zero_cut_kernel);
        expect(fused.last_dispatch_stats().cut_spills == 0u);
        for (uint t = 0u; t < N; ++t) {
            expect(pt_out[t] == sm_out[t]);
            expect(pt_det[t] == sm_det[t]);
            expect(fu_out[t] == sm_out[t]);
            expect(fu_det[t] == sm_det[t]);
            expect(wf_out[t] == sm_out[t]);
            expect(wf_det[t] == sm_det[t]);
            expect(sm_det[t] == sm_out[t] + 42u);
        }

        // Unhandled read-only annotation (fallback::ignore) must also collapse to 1 zero-cut shader.
        Coroutine<void(Buffer<uint>)> ann_coro = [](BufferUInt out) {
            UInt tid = dispatch_id().x;
            UInt v = tid + 7u;
            $suspend("ann_cut", coro_annotation("luisa.test.fused.ignorable_ann").read("v", v));
            out.write(tid, v * 2u);
        };
        FusedCoroScheduler ann_fused{device, ann_coro};
        ann_fused.finalize();
        expect(!ann_fused.uses_cut_runtime());
        expect(ann_fused.compiled_shader_count() == 1u);
        std::vector<uint> ann_out(N, 0u);
        stream << out_buf.copy_from(ann_out.data()) << synchronize();
        stream << ann_fused(out_buf).dispatch(N)
               << out_buf.copy_to(ann_out.data())
               << synchronize();
        for (uint t = 0u; t < N; ++t) {
            expect(ann_out[t] == (t + 7u) * 2u);
        }
    };

    "wavefront_admits_independent_misses_before_polling_an_immediate_ticket"_test = [&] {
        luisa::test::coro_test::ScopedEnvVar proactive{"LUISA_CORO_ASYNC_PROACTIVE_PCT", "25"};
        constexpr auto n = 61u;
        auto out = device.create_buffer<uint>(n);
        Coroutine<void(Buffer<uint>)> work = [](BufferUInt result) {
            auto tid = dispatch_id().x;
            UInt v = tid * 13u;
            $if ((tid & 1u) == 0u) {
                $suspend("miss_a", coro_stage("luisa.test.fast_a").read_write("val", v).blocking_async());
            }
            $else {
                $suspend("miss_b", coro_stage("luisa.test.fast_b").read_write("val", v).blocking_async());
            };
            result.write(tid, v);
        };

        for (auto slots : {1u, 2u}) {
            auto stats = std::make_shared<AsyncOpStats>();
            WavefrontCoroSchedulerConfig cfg;
            cfg.thread_count = 64u;
            cfg.execution_block_size = 32u;
            cfg.largest_continuation_first = true;
            cfg.max_async_in_flight_batches = slots;
            WavefrontCoroScheduler wf{device, work, cfg};
            wf.register_extension_handler(
                stream, [&](WavefrontCoroExtensionPrepareContext &ctx,
                            const WavefrontCoroExtensionStage &stage)
                            -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                    if (!stage.extension) { return nullptr; }
                    const auto name = stage.extension->schema();
                    const auto delta = name == "luisa.test.fast_a" ? 1u : 3u;
                    return luisa::make_unique<DeferredFilteredAsyncAddHandler>(
                        luisa::string{name}, delta, false, ctx, stage, stats, slots, 0u);
                });
            wf.finalize();
            std::array<uint, n> observed{};
            stream << wf(out).dispatch(n)
                   << out.copy_to(observed.data()) << synchronize();
            expect(stats->peak_batches == slots) << "eligible ready batches share the configured capacity";
            expect(stats->pending_batches == 0u);
            expect(stats->submit_visits == n);
            expect(stats->publish_visits == n);
            for (uint i = 0u; i < n; ++i) {
                expect(observed[i] == i * 13u + ((i & 1u) ? 3u : 1u));
            }
        }
    };

    "fused_resident_fast_path_zero_spills_and_selective_blocking_async_cut"_test = [&] {
        constexpr uint N = 256u;
        auto out_buf = device.create_buffer<uint>(N);

        Coroutine<void(Buffer<uint>, uint)> coro =
            [](BufferUInt out, UInt miss_divisor) {
                UInt tid = dispatch_id().x;
                UInt dormant = tid * 17u + 3u;
                UInt val = tid + 5u;
                $suspend("non_cut_step_a");
                val = val + 1u;
                $if ((miss_divisor != 0u) & ((tid % compute::max(miss_divisor, 1u)) == 0u)) {
                    $suspend("ooc_miss_cut",
                             coro_stage("luisa.test.fused.ooc_add")
                                 .read_write("val", val)
                                 .blocking_async());
                };
                $suspend("non_cut_step_b");
                out.write(tid, val + dormant);
            };

        auto fused_stats = std::make_shared<AsyncOpStats>();
        FusedCoroScheduler fused{
            device, coro,
            FusedCoroSchedulerConfig{
                .thread_count = 64u,
                .execution_block_size = 64u,
                .report_stats = true}};
        fused.register_extension_handler(
            stream,
            [&](WavefrontCoroExtensionPrepareContext &ctx,
                const WavefrontCoroExtensionStage &stage)
                -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                if (stage.extension != nullptr &&
                    stage.extension->schema() == "luisa.test.fused.ooc_add") {
                    return luisa::make_unique<DeferredFilteredAsyncAddHandler>(
                        "fused-ooc-add", 100u, true, ctx, stage, fused_stats);
                }
                return nullptr;
            });
        fused.finalize();
        expect(fused.uses_cut_runtime());
        // Single-domain filtered cut runtime compiles 4 tiny utility kernels +
        // 1 unified Domain-0 entry/resume kernel (5 total, not 6 duplicated).
        expect(fused.compiled_shader_count() == 5u);

        // Pass 1: 100% resident (miss_divisor == 0) -> 0 global spills, 0 extension dispatches!
        std::vector<uint> res_out(N, 0u);
        stream << out_buf.copy_from(res_out.data()) << synchronize();
        stream << fused(out_buf, 0u).dispatch(N)
               << out_buf.copy_to(res_out.data())
               << synchronize();
        expect(fused.last_dispatch_stats().cut_spills == 0u);
        expect(fused.last_dispatch_stats().extension_count == 0u);
        expect(fused_stats->submit_visits == 0u);
        for (uint t = 0u; t < N; ++t) {
            expect(res_out[t] == (t + 6u) + (t * 17u + 3u));
        }

        // Pass 2: 1/4 of lanes hit OOC miss (with filtered advance retrying odd slots once).
        std::vector<uint> miss_out(N, 0u);
        stream << out_buf.copy_from(miss_out.data()) << synchronize();
        stream << fused(out_buf, 4u).dispatch(N)
               << out_buf.copy_to(miss_out.data())
               << synchronize();
        expect(fused.last_dispatch_stats().cut_spills == N / 4u);
        expect(fused_stats->submit_visits >= N / 4u);
        expect(fused_stats->publish_visits >= N / 4u);
        expect(fused_stats->filter_visits >= N / 4u);

        // Compare against WavefrontCoroScheduler with the exact same handler semantics
        // (without filtered retry double-add: test exact values directly).
        for (uint t = 0u; t < N; ++t) {
            const uint dormant = t * 17u + 3u;
            const uint base_v = t + 6u;
            if ((t % 4u) == 0u) {
                // Ready on pass 1 adds +100; retried slots run publish_async twice (+200).
                expect(miss_out[t] == base_v + 100u + dormant ||
                       miss_out[t] == base_v + 200u + dormant);
            } else {
                expect(miss_out[t] == base_v + dormant);
            }
        }
    };

    "fused_child_domain_ooc_cut_shared_read_omission_and_mixed_spawn"_test = [&] {
        constexpr uint N = 128u;
        constexpr uint child_cap = 16u;
        auto in_v0 = device.create_buffer<float4>(N);
        auto in_tags = device.create_buffer<uint4>(N);
        auto out_buf = device.create_buffer<uint>(N);

        std::vector<float4> host_v0(N);
        std::vector<uint4> host_tags(N);
        for (uint t = 0u; t < N; ++t) {
            host_v0[t] = make_float4(static_cast<float>(t + 1u), 2.0f, 3.0f, 4.0f);
            host_tags[t] = make_uint4(t, t * 2u, t * 3u, t + 50u);
        }
        stream << in_v0.copy_from(host_v0.data())
               << in_tags.copy_from(host_tags.data())
               << synchronize();

        Coroutine<void(Buffer<float4>, Buffer<uint4>, Buffer<uint>)> coro =
            [](BufferFloat4 v0_buf, BufferUInt4 tag_buf, BufferUInt out) {
                UInt tid = dispatch_id().x;
                Float4 v0 = v0_buf.read(tid);
                UInt4 tags = tag_buf.read(tid);

                // Site 1: cut-free $await (executes inline in registers!).
                UInt reg_a = 0u;
                UInt reg_b = 0u;
                $await {
                    $async("reg_stolen") {
                        $suspend("reg_s0");
                        reg_a = tid + 2u;
                    };
                    $async("reg_child") {
                        $suspend("reg_c0");
                        reg_b = tags.x + 3u;
                    };
                };

                // Site 2: child domain has blocking_async OOC cut + shared_read omission.
                UInt cut_stolen = 0u;
                UInt cut_worker = 0u;
                $await {
                    $async("cut_stolen_j") {
                        $suspend("cut_s_mid");
                        cut_stolen = reg_a + reg_b + 7u;
                    };
                    $async("cut_worker_j") {
                        UInt acc = tid * 3u + 1u;
                        $suspend("child_ooc_cut",
                                 coro_stage("luisa.test.fused.child_ooc")
                                     .read_write("val", acc)
                                     .blocking_async());
                        $suspend("child_after_cut");
                        cut_worker = cast<uint>(v0.x) + tags.w + acc;
                    };
                };
                out.write(tid, cut_stolen + cut_worker);
            };

        const auto &g = coro.graph();
        expect(g.spawn_edge_count() == 2u) << fatal;
        const auto &cut_se = g.spawn_edge(1u);
        expect(cut_se.jobs.size() == 1u) << fatal;
        const size_t child_d = cut_se.jobs[0].child_domain_id;
        expect(!cut_se.jobs[0].shared_read_mappings.empty());

        auto fu_stats = std::make_shared<AsyncOpStats>();
        auto wf_stats = std::make_shared<AsyncOpStats>();

        FusedCoroScheduler fused{
            device, coro,
            FusedCoroSchedulerConfig{
                .thread_count = 32u,
                .child_frame_capacity = child_cap,
                .execution_block_size = 64u,
                .shader_compile_threads = 4u,
                .report_stats = true}};
        fused.register_extension_handler(
            stream,
            [&](WavefrontCoroExtensionPrepareContext &ctx,
                const WavefrontCoroExtensionStage &stage)
                -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                if (stage.extension != nullptr &&
                    stage.extension->schema() == "luisa.test.fused.child_ooc") {
                    return luisa::make_unique<DeferredFilteredAsyncAddHandler>(
                        "fused-child-ooc", 200u, false, ctx, stage, fu_stats);
                }
                return nullptr;
            });
        fused.finalize();
        expect(fused.uses_cut_runtime());
        // 3 utility (non-filtered) + 1 admit + 1 unified Domain-0 + 1 child-domain resume = 6.
        expect(fused.compiled_shader_count() == 6u);

        // Verify shared_read omission on child domain SOA layout.
        const auto &child_layout = fused.domain_frame_layout(child_d);
        // total_size() describes the user payload only. Both sides of
        // this comparison must include the seven logical header fields.
        const auto full = CoroFrameStorageLayout::make_runtime_soa(
            g.frame_domain(child_d).frame_desc, child_cap);
        size_t borrowed = 0u;
        for (const auto &m : cut_se.jobs[0].shared_read_mappings) {
            expect(child_layout.field_strides[m.child_field_index] == 0u);
            borrowed += full.field_strides[m.child_field_index];
        }
        expect(borrowed > 0u);
        expect(child_layout.frame_stride + borrowed <= full.frame_stride);
        expect(child_layout.size_bytes < full.size_bytes);

        WavefrontCoroScheduler wf{
            device, coro,
            WavefrontCoroSchedulerConfig{
                .thread_count = 32u,
                .execution_block_size = 64u,
                .child_frame_capacity = child_cap}};
        wf.register_extension_handler(
            stream,
            [&](WavefrontCoroExtensionPrepareContext &ctx,
                const WavefrontCoroExtensionStage &stage)
                -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                if (stage.extension != nullptr &&
                    stage.extension->schema() == "luisa.test.fused.child_ooc") {
                    return luisa::make_unique<DeferredFilteredAsyncAddHandler>(
                        "wf-child-ooc", 200u, false, ctx, stage, wf_stats);
                }
                return nullptr;
            });

        std::vector<uint> fu_out(N, 0u);
        std::vector<uint> wf_out(N, 0u);
        stream << out_buf.copy_from(fu_out.data()) << synchronize();
        stream << fused(in_v0, in_tags, out_buf).dispatch(N)
               << out_buf.copy_to(fu_out.data())
               << synchronize();

        stream << out_buf.copy_from(wf_out.data()) << synchronize();
        stream << wf(in_v0, in_tags, out_buf).dispatch(N)
               << out_buf.copy_to(wf_out.data())
               << synchronize();

        expect(fu_stats->submit_visits == N);
        expect(fu_stats->publish_visits == N);
        expect(wf_stats->submit_visits == N);
        for (uint t = 0u; t < N; ++t) {
            const uint exp_v = ((t + 2u) + (t + 3u) + 7u) + ((t + 1u) + (t + 50u) + (t * 3u + 1u + 200u));
            expect(fu_out[t] == exp_v);
            expect(wf_out[t] == exp_v);
        }
    };

    "fused_last_arrival_requeues_into_a_full_resume_ring"_test = [&] {
        constexpr uint capacity = 1024u;
        constexpr uint n = capacity * 2u + 37u;
        Coroutine<void(Buffer<uint>, Buffer<uint>, uint)> group =
            [](BufferUInt out, BufferUInt visits, UInt misses) {
                UInt id = dispatch_id().x;
                UInt a = 0u;
                UInt b = 0u;
                $await {
                    $async("parent") {
                        $suspend("parent_mid");
                        a = id * 5u + 13u;
                    };
                    $async("child") {
                        UInt value = id * 3u + 7u;
                        $if(id < misses) {
                            $suspend("optional_miss", coro_stage("luisa.test.fused.optional_miss")
                                                            .read_write("val", value)
                                                            .blocking_async());
                        };
                        b = value;
                    };
                };
                visits.atomic(id).fetch_add(1u);
                out.write(id, a + b);
            };

        // Model the worst legal workgroup order: publish a whole new
        // generation in reverse before reading any old slot. Cross UINT_MAX
        // without billions of enqueues and verify both concrete planners.
        namespace plan = luisa::compute::coro::detail;
        auto check_ring = [](const auto &q, bool refill) {
            constexpr uint base = ~3u;
            const auto n = q.capacity;
            const auto count = refill ? n * 2u : n;
            expect(std::has_single_bit(q.ring_cap));
            expect(q.ring_cap >= count) << fatal;
            std::vector<uint> slots(q.ring_cap, ~0u);
            for (uint i = count; i-- > 0u;) {
                slots[(base + i) % q.ring_cap] = i;
            }
            for (uint i = 0u; i < count; ++i) {
                if (slots[(base + i) % q.ring_cap] != i) {
                    expect(false) << "aliased ticket" << i << q.ring_cap;
                    break;
                }
            }
        };
        for (uint c : {6u, 1024u, 393216u}) {
            const auto &g = group.graph();
            auto fused = plan::build_fused_coro_plan(
                g, group.frame_desc(), {.thread_count = c, .child_frame_capacity = c}, false);
            for (const auto &q : fused.queues) {
                check_ring(q, q.kind == plan::FusedQueueInfo::Kind::resume);
            }
            auto wave = plan::build_wavefront_multidomain_plan(
                g, group.frame_desc(), {.thread_count = c, .child_frame_capacity = c}, false, 0u);
            for (const auto &q : wave.side_queues) {
                check_ring(q, q.kind == plan::WavefrontSideQueueInfo::Kind::node);
            }
        }

        // The cut is present in the graph even when all rays hit. In that
        // case the child can finish before its parent reads the resume ring.
        auto stats = std::make_shared<AsyncOpStats>();
        FusedCoroScheduler scheduler{
            device, group, FusedCoroSchedulerConfig{
                               .thread_count = capacity,
                               .child_frame_capacity = capacity,
                               .execution_block_size = 64u}};
        scheduler.register_extension_handler(
            stream, [&](WavefrontCoroExtensionPrepareContext &ctx,
                        const WavefrontCoroExtensionStage &stage)
                -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                if (stage.extension && stage.extension->schema() == "luisa.test.fused.optional_miss") {
                    return luisa::make_unique<DeferredFilteredAsyncAddHandler>(
                        "optional-miss", 200u, false, ctx, stage, stats);
                }
                return nullptr;
            });
        scheduler.finalize();
        expect(scheduler.uses_cut_runtime());
        expect(scheduler.device_memory_usage() == scheduler.planned_device_memory_usage());
        auto out = device.create_buffer<uint>(n);
        auto visits = device.create_buffer<uint>(n);
        for (uint misses : {0u, 37u}) {
            std::vector<uint> counts(n, 0u);
            std::vector<uint> values(n, ~0u);
            stream << visits.copy_from(counts.data()) << out.copy_from(values.data());
            stream << scheduler(out, visits, misses).dispatch(n)
                   << visits.copy_to(counts.data()) << out.copy_to(values.data()) << synchronize();
            expect(stats->submit_visits == misses && stats->publish_visits == misses);
            for (uint i = 0u; i < n; ++i) {
                expect(counts[i] == 1u) << i;
                expect(values[i] == i * 8u + 20u + (i < misses ? 200u : 0u)) << i;
            }
        }
    };

    "fused_before_resume_annotation_parity"_test = [&] {
        constexpr uint N = 128u;
        auto out_buf = device.create_buffer<uint>(N);

        Coroutine<void(Buffer<uint>)> coro = [](BufferUInt out) {
            UInt tid = dispatch_id().x;
            UInt v = tid * 5u + 9u;
            $suspend("obs_cut", coro_annotation("luisa.test.fused.obs").read("v", v));
            out.write(tid, v + 1u);
        };

        auto fu_visits = std::make_shared<uint>(0u);
        auto wf_visits = std::make_shared<uint>(0u);

        FusedCoroScheduler fused{
            device, coro,
            FusedCoroSchedulerConfig{
                .thread_count = 32u,
                .execution_block_size = 64u,
                .shader_compile_threads = 4u}};
        fused.register_extension_handler(
            stream,
            [&](WavefrontCoroExtensionPrepareContext &,
                const WavefrontCoroExtensionStage &stage)
                -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                if (stage.extension != nullptr &&
                    stage.extension->schema() == "luisa.test.fused.obs") {
                    return luisa::make_unique<BeforeResumeObserveHandler>(fu_visits);
                }
                return nullptr;
            });

        WavefrontCoroScheduler wf{
            device, coro,
            WavefrontCoroSchedulerConfig{
                .thread_count = 32u,
                .execution_block_size = 64u}};
        wf.register_extension_handler(
            stream,
            [&](WavefrontCoroExtensionPrepareContext &,
                const WavefrontCoroExtensionStage &stage)
                -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                if (stage.extension != nullptr &&
                    stage.extension->schema() == "luisa.test.fused.obs") {
                    return luisa::make_unique<BeforeResumeObserveHandler>(wf_visits);
                }
                return nullptr;
            });

        std::vector<uint> fu_out(N, 0u);
        std::vector<uint> wf_out(N, 0u);
        stream << out_buf.copy_from(fu_out.data()) << synchronize();
        stream << fused(out_buf).dispatch(N)
               << out_buf.copy_to(fu_out.data())
               << synchronize();

        stream << out_buf.copy_from(wf_out.data()) << synchronize();
        stream << wf(out_buf).dispatch(N)
               << out_buf.copy_to(wf_out.data())
               << synchronize();

        expect(*fu_visits == N);
        expect(*wf_visits == N);
        for (uint t = 0u; t < N; ++t) {
            expect(fu_out[t] == t * 5u + 10u);
            expect(wf_out[t] == fu_out[t]);
        }
    };

    "fused_rejects_stale_and_wrong_slot_async_tickets"_test = [&] {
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
            [[nodiscard]] luisa::string_view name() const noexcept override { return "fused-ticket-probe"; }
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
                                 coro_stage("luisa.test.fused.ticket_probe")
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
                FusedCoroSchedulerConfig cfg;
                cfg.thread_count = 16u;
                cfg.child_frame_capacity = 5u;
                cfg.execution_block_size = 32u;
                cfg.max_async_in_flight_batches = 1u;
                FusedCoroScheduler fused{device, coro, cfg};
                fused.register_extension_handler(
                    stream,
                    [&](WavefrontCoroExtensionPrepareContext &,
                        const WavefrontCoroExtensionStage &stage)
                        -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                        if (stage.extension != nullptr &&
                            stage.extension->schema() == "luisa.test.fused.ticket_probe") {
                            return luisa::make_unique<TicketProbe>(counts, fault);
                        }
                        return nullptr;
                    });
                std::vector<uint> got(N, 0u);
                stream << out_buf.copy_from(got.data()) << synchronize();
                stream << fused(out_buf).dispatch(N)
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

    "fused_shared_async_domain_same_and_cross_frame_domains"_test = [&] {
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
                return _is_even ? "fused-shared-even" : "fused-shared-odd";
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

        // (a) Same-domain dual-stage (domain 0 and $await child) sharing 1-slot async_domain.
        for (bool use_spawn : {false, true}) {
            Coroutine<void(Buffer<uint>)> coro = [use_spawn](BufferUInt out) {
                UInt tid = dispatch_id().x;
                UInt val = tid + 10u;
                auto body = [&] {
                    UInt p = val * 2u;
                    $if ((tid & 1u) == 0u) {
                        $suspend("even_cut",
                                 coro_stage("luisa.test.fused.shared.even")
                                     .read("p", p)
                                     .blocking_async()
                                     .async_domain("luisa.test.fused.shared_cache"));
                    } $else {
                        $suspend("odd_cut",
                                 coro_stage("luisa.test.fused.shared.odd")
                                     .read("p", p)
                                     .blocking_async()
                                     .async_domain("luisa.test.fused.shared_cache"));
                    };
                    val = p + 3u;
                };
                if (use_spawn) {
                    $await {
                        $async("fused_shared_child") { body(); };
                    };
                } else {
                    body();
                }
                out.write(tid, val);
            };
            SharedDomainCounts counts{};
            FusedCoroSchedulerConfig cfg;
            cfg.thread_count = 16u;
            cfg.child_frame_capacity = 5u;
            cfg.execution_block_size = 32u;
            cfg.max_async_in_flight_batches = 1u;
            FusedCoroScheduler fused{device, coro, cfg};
            fused.register_extension_handler(
                stream,
                [&](WavefrontCoroExtensionPrepareContext &,
                    const WavefrontCoroExtensionStage &stage)
                    -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                    if (stage.extension == nullptr) { return nullptr; }
                    if (stage.extension->schema() == "luisa.test.fused.shared.even") {
                        return luisa::make_unique<SharedDomainProbe>(counts, 1u, true);
                    }
                    if (stage.extension->schema() == "luisa.test.fused.shared.odd") {
                        return luisa::make_unique<SharedDomainProbe>(counts, 1u, false);
                    }
                    return nullptr;
                });
            std::vector<uint> got(N, 0u);
            stream << out_buf.copy_from(got.data()) << synchronize();
            stream << fused(out_buf).dispatch(N) << out_buf.copy_to(got.data()) << synchronize();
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
                         coro_stage("luisa.test.fused.cross.d0")
                             .read("v", d0_v)
                             .blocking_async()
                             .async_domain("luisa.test.fused.cross_vt"));
                UInt c_res = 0u;
                $await {
                    $async("fused_cross_child") {
                        UInt cv = d0_v * 3u;
                        $suspend("child_shared",
                                 coro_stage("luisa.test.fused.cross.child")
                                     .read("v", cv)
                                     .blocking_async()
                                     .async_domain("luisa.test.fused.cross_vt"));
                        c_res = cv + 7u;
                    };
                };
                out.write(tid, d0_v + c_res);
            };
            SharedDomainCounts counts{};
            FusedCoroSchedulerConfig cfg;
            cfg.thread_count = 16u;
            cfg.child_frame_capacity = 8u;
            cfg.execution_block_size = 32u;
            cfg.max_async_in_flight_batches = 2u;
            FusedCoroScheduler fused{device, cross_coro, cfg};
            fused.register_extension_handler(
                stream,
                [&](WavefrontCoroExtensionPrepareContext &,
                    const WavefrontCoroExtensionStage &stage)
                    -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                    if (stage.extension == nullptr) { return nullptr; }
                    if (stage.extension->schema() == "luisa.test.fused.cross.d0") {
                        return luisa::make_unique<SharedDomainProbe>(counts, 1u, true);
                    }
                    if (stage.extension->schema() == "luisa.test.fused.cross.child") {
                        return luisa::make_unique<SharedDomainProbe>(counts, 1u, false);
                    }
                    return nullptr;
                });
            std::vector<uint> got(N, 0u);
            stream << out_buf.copy_from(got.data()) << synchronize();
            stream << fused(out_buf).dispatch(N) << out_buf.copy_to(got.data()) << synchronize();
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

    "fused_zero_extension_register_handler_is_noop"_test = [&] {
        auto &device = dc.device;
        Coroutine<void(Buffer<uint>)> simple = [](BufferUInt out) {
            UInt tid = dispatch_id().x;
            out.write(tid, tid * 7u + 1u);
        };
        auto stream = device.create_stream();
        FusedCoroSchedulerConfig cfg;
        cfg.thread_count = 32u;
        cfg.execution_block_size = 32u;
        FusedCoroScheduler fused{device, simple, cfg};
        uint prepare_calls = 0u;
        fused.register_extension_handler(
            stream,
            [&](WavefrontCoroExtensionPrepareContext &,
                const WavefrontCoroExtensionStage &)
                -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                ++prepare_calls;
                return nullptr;
            });
        fused.finalize();
        expect(prepare_calls == 0u);
        expect(!fused.uses_cut_runtime());
        expect(fused.compiled_shader_count() == 1u);

        constexpr uint N = 64u;
        auto out_buf = device.create_buffer<uint>(N);
        std::vector<uint> got(N, 0u);
        stream << out_buf.copy_from(got.data()) << synchronize();
        stream << fused(out_buf).dispatch(N) << out_buf.copy_to(got.data()) << synchronize();
        for (uint t = 0u; t < N; ++t) {
            expect(got[t] == t * 7u + 1u);
        }
    };

    "coro_scheduler_device_memory_usage_all_five_schedulers"_test = [&] {
        auto &device = dc.device;
        auto stream = device.create_stream();

        Coroutine<void(Buffer<uint>)> simple = [](BufferUInt out) {
            UInt tid = dispatch_id().x;
            UInt x = tid + 1u;
            $suspend("mid");
            out.write(tid, x * 2u);
        };

        // 1. StateMachine: zero device allocations.
        {
            std::unique_ptr<CoroScheduler<Buffer<uint>>> base =
                std::make_unique<StateMachineCoroScheduler<Buffer<uint>>>(device, simple);
            const auto mem = base->device_memory_usage();
            expect(mem == CoroSchedulerDeviceMemoryUsage{});
            expect(mem.resident_bytes() == 0ull);
            expect(mem.peak_bytes() == 0ull);
        }

        // 2. PersistentThreads: exact _global_frames + _global (4B), 0 transient.
        {
            PersistentThreadsCoroSchedulerConfig cfg;
            cfg.thread_count = 64u;
            cfg.block_size = 32u;
            cfg.global_memory_frames = false;
            std::unique_ptr<CoroScheduler<Buffer<uint>>> shared_base =
                std::make_unique<PersistentThreadsCoroScheduler<Buffer<uint>>>(device, simple, cfg);
            const auto m_shared = shared_base->device_memory_usage();
            expect(m_shared.frame_bytes > 0ull);
            expect(m_shared.other_resident_bytes == sizeof(uint));
            expect(m_shared.dispatch_transient_peak_bytes == 0ull);

            cfg.global_memory_frames = true;
            std::unique_ptr<CoroScheduler<Buffer<uint>>> global_base =
                std::make_unique<PersistentThreadsCoroScheduler<Buffer<uint>>>(device, simple, cfg);
            const auto m_global = global_base->device_memory_usage();
            expect(m_global.frame_bytes > m_shared.frame_bytes);
            expect(m_global.other_resident_bytes == sizeof(uint));
            expect(m_global.dispatch_transient_peak_bytes == 0ull);
        }

        // 3. GraphWavefront: frame_buffer + queues/counts/work/dispatch/snapshots (+ optional tail_offsets).
        {
            GraphWavefrontCoroSchedulerConfig cfg;
            cfg.thread_count = 64u;
            cfg.execution_block_size = 32u;
            cfg.tail_megakernel_threshold = 0u;
            using Graph = GraphWavefrontCoroScheduler<Buffer<uint>>;
            auto quote_no_tail = Graph::quote_device_memory(device, simple, cfg);
            auto gw_no_tail =
                std::make_unique<GraphWavefrontCoroScheduler<Buffer<uint>>>(device, simple, cfg);
            const uint node_count = gw_no_tail->node_count();
            CoroScheduler<Buffer<uint>> &base_no_tail = *gw_no_tail;
            const auto m0 = base_no_tail.device_memory_usage();
            expect(quote_no_tail == m0);
            expect(base_no_tail.planned_device_memory_usage() == m0);
            expect(m0.frame_bytes > 0ull);
            expect(m0.other_resident_bytes > 0ull);
            expect(m0.dispatch_transient_peak_bytes == 0ull);

            cfg.tail_megakernel_threshold = 16u;
            auto quote_tail = Graph::quote_device_memory(device, simple, cfg);
            std::unique_ptr<CoroScheduler<Buffer<uint>>> base_tail =
                std::make_unique<GraphWavefrontCoroScheduler<Buffer<uint>>>(device, simple, cfg);
            const auto m1 = base_tail->device_memory_usage();
            expect(quote_tail == m1);
            expect(base_tail->planned_device_memory_usage() == m1);
            expect(m1.frame_bytes == m0.frame_bytes);
            expect(m1.other_resident_bytes == m0.other_resident_bytes + node_count * sizeof(uint));
            expect(m1.dispatch_transient_peak_bytes == 0ull);

            // Selective, single-slot scheduling can sort by a live exported
            // key. Speculative readbacks disable the sort and all its storage.
            Coroutine<void(Buffer<uint>)> hinted = [](BufferUInt out) noexcept {
                UInt tid = dispatch_id().x;
                UInt key = tid % 7u;
                $suspend("sort_me", coro_frame_export("coro_hint", key));
                out.write(tid, key);
            };
            cfg.thread_count = 67u;
            cfg.global_memory_soa = false;
            cfg.hint_fields = {"sort_me"};
            cfg.hint_range = 7u;
            cfg.selective_scheduling = true;
            cfg.counter_readback_pipeline_depth = 1u;
            cfg.hint_partition_size = 32u;
            for (auto batch : {1u, 3u}) {
                cfg.counter_readback_batch_size = batch;
                const auto quote = Graph::quote_device_memory(device, hinted, cfg);
                Graph graph{device, hinted, cfg};
                expect(quote == graph.device_memory_usage());
                expect(quote == graph.planned_device_memory_usage());
                expect(graph.config().hint_fields.empty() == (batch != 1u));
                auto no_hint = cfg;
                no_hint.hint_fields.clear();
                const auto unsorted = Graph::quote_device_memory(device, hinted, no_hint);
                const auto expected_sort = batch != 1u ? 0ull :
                    3ull * cfg.thread_count * sizeof(uint) +
                        radix_sort::temp_storage::required_bytes(cfg.thread_count, 21u);
                expect(quote.frame_bytes == unsorted.frame_bytes);
                expect(quote.other_resident_bytes ==
                       unsorted.other_resident_bytes + expected_sort);
            }
        }

        // 4. FusedCoroScheduler: zero-cut == {0,0,0}; single-cut exact other_resident + transient.
        {
            FusedCoroSchedulerConfig fcfg;
            fcfg.thread_count = 64u;
            fcfg.execution_block_size = 32u;
            std::unique_ptr<CoroScheduler<Buffer<uint>>> zero_base =
                std::make_unique<FusedCoroScheduler<Buffer<uint>>>(device, simple, fcfg);
            expect(zero_base->device_memory_usage() == CoroSchedulerDeviceMemoryUsage{});

            Coroutine<void(Buffer<uint>)> single_ext = [](BufferUInt out) {
                UInt tid = dispatch_id().x;
                UInt v = tid + 1u;
                $suspend("ext_cut", coro_stage("luisa.test.mem.ext").read_write("val", v).blocking_async());
                out.write(tid, v);
            };
            // Free and resume rings can publish a new generation while
            // consuming the previous one. Extension indices have a separate
            // scratch copy. Four tails, a join slot and a child head remain.
            const auto ring_words = 2ull * std::bit_ceil(2u * fcfg.thread_count) +
                                    std::bit_ceil(fcfg.thread_count);
            const auto sync_bytes = (ring_words + fcfg.thread_count + 6ull) * sizeof(uint);
            // (a) No filtered advance or asynchronous storage.
            {
                auto visits = std::make_shared<uint>(0u);
                auto fused = std::make_unique<FusedCoroScheduler<Buffer<uint>>>(device, single_ext, fcfg);
                fused->register_extension_handler(
                    stream,
                    [&](WavefrontCoroExtensionPrepareContext &,
                        const WavefrontCoroExtensionStage &stage)
                        -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                        if (stage.extension && stage.extension->schema() == "luisa.test.mem.ext") {
                            return luisa::make_unique<BeforeResumeObserveHandler>(visits);
                        }
                        return nullptr;
                    });
                CoroScheduler<Buffer<uint>> &base = *fused;
                base.finalize();
                const auto m = base.device_memory_usage();
                expect(m.frame_bytes == std::max<uint64_t>(fused->domain_frame_layout(0u).size_bytes, 16ull));
                expect(m.other_resident_bytes == sync_bytes);
                expect(m.dispatch_transient_peak_bytes == 0ull);
            }
            // (b) The filtered cut adds one ready flag per frame.
            {
                auto stats = std::make_shared<AsyncOpStats>();
                auto fused = std::make_unique<FusedCoroScheduler<Buffer<uint>>>(device, single_ext, fcfg);
                fused->register_extension_handler(
                    stream,
                    [&](WavefrontCoroExtensionPrepareContext &ctx,
                        const WavefrontCoroExtensionStage &stage)
                        -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                        if (stage.extension && stage.extension->schema() == "luisa.test.mem.ext") {
                            return luisa::make_unique<DeferredFilteredAsyncAddHandler>(
                                "vt-like", 1u, true, ctx, stage, stats);
                        }
                        return nullptr;
                    });
                CoroScheduler<Buffer<uint>> &base = *fused;
                base.finalize();
                const auto m = base.device_memory_usage();
                expect(m.frame_bytes == std::max<uint64_t>(fused->domain_frame_layout(0u).size_bytes, 16ull));
                expect(m.other_resident_bytes == sync_bytes + fcfg.thread_count * sizeof(uint));
                expect(m.dispatch_transient_peak_bytes == fcfg.thread_count * sizeof(uint));
            }
        }

        // 5. Multi-domain ($await) Wavefront & Fused: child frames + side resident + async transient peak.
        {
            Coroutine<void(Buffer<uint>)> cross_coro = [](BufferUInt out) {
                UInt tid = dispatch_id().x;
                UInt d0_v = tid + 5u;
                $suspend("d0_async",
                         coro_stage("luisa.test.mem.d0")
                             .read_write("val", d0_v)
                             .blocking_async()
                             .async_domain("luisa.test.mem.dom_a"));
                UInt c_res = 0u;
                $await {
                    $async("mem_child") {
                        UInt cv = d0_v * 2u;
                        $suspend("child_async",
                                 coro_stage("luisa.test.mem.child")
                                     .read_write("val", cv)
                                     .blocking_async()
                                     .async_domain("luisa.test.mem.dom_b"));
                        c_res = cv + 1u;
                    };
                };
                out.write(tid, d0_v + c_res);
            };

            // Wavefront: Domain 0 async is in-place (0 transient), child async allocates up to child_cap * 4.
            {
                auto stats = std::make_shared<AsyncOpStats>();
                WavefrontCoroSchedulerConfig wcfg;
                wcfg.thread_count = 32u;
                wcfg.child_frame_capacity = 12u;
                wcfg.execution_block_size = 32u;
                wcfg.max_async_in_flight_batches = 2u;
                auto wf = std::make_unique<WavefrontCoroScheduler<Buffer<uint>>>(device, cross_coro, wcfg);
                wf->register_extension_handler(
                    stream,
                    [&](WavefrontCoroExtensionPrepareContext &ctx,
                        const WavefrontCoroExtensionStage &stage)
                        -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                        if (stage.extension &&
                            (stage.extension->schema() == "luisa.test.mem.d0" ||
                             stage.extension->schema() == "luisa.test.mem.child")) {
                            return luisa::make_unique<DeferredFilteredAsyncAddHandler>(
                                "wf-async", 1u, true, ctx, stage, stats);
                        }
                        return nullptr;
                    });
                CoroScheduler<Buffer<uint>> &base = *wf;
                const auto before_fin = base.device_memory_usage();
                expect(before_fin.dispatch_transient_peak_bytes == wcfg.child_frame_capacity * sizeof(uint));
                base.finalize();
                const auto after_fin = base.device_memory_usage();
                const uint64_t expected_frames =
                    wf->domain_frame_layout(0u).size_bytes +
                    std::max<uint64_t>(wf->domain_frame_layout(1u).size_bytes, 16ull);
                expect(after_fin.frame_bytes == expected_frames);
                expect(after_fin.other_resident_bytes ==
                       before_fin.other_resident_bytes + wcfg.thread_count * sizeof(uint));
                expect(after_fin.dispatch_transient_peak_bytes == wcfg.child_frame_capacity * sizeof(uint));
            }

            // Fused cross-domain with independent domains: cap=1 -> max(32,12)*4, cap=2 -> (32+12)*4.
            for (uint cap_limit : {1u, 2u}) {
                auto stats = std::make_shared<AsyncOpStats>();
                FusedCoroSchedulerConfig fcfg;
                fcfg.thread_count = 32u;
                fcfg.child_frame_capacity = 12u;
                fcfg.execution_block_size = 32u;
                fcfg.max_async_in_flight_batches = cap_limit;
                auto fused = std::make_unique<FusedCoroScheduler<Buffer<uint>>>(device, cross_coro, fcfg);
                fused->register_extension_handler(
                    stream,
                    [&](WavefrontCoroExtensionPrepareContext &ctx,
                        const WavefrontCoroExtensionStage &stage)
                        -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                        if (stage.extension &&
                            (stage.extension->schema() == "luisa.test.mem.d0" ||
                             stage.extension->schema() == "luisa.test.mem.child")) {
                            return luisa::make_unique<DeferredFilteredAsyncAddHandler>(
                                "fused-async", 1u, false, ctx, stage, stats);
                        }
                        return nullptr;
                    });
                CoroScheduler<Buffer<uint>> &base = *fused;
                base.finalize();
                const auto m = base.device_memory_usage();
                const uint64_t expected_frames =
                    std::max<uint64_t>(fused->domain_frame_layout(0u).size_bytes, 16ull) +
                    std::max<uint64_t>(fused->domain_frame_layout(1u).size_bytes, 16ull);
                const uint64_t expected_transient =
                    cap_limit == 1u ? 32ull * sizeof(uint) : (32ull + 12ull) * sizeof(uint);
                expect(m.frame_bytes == expected_frames);
                expect(m.other_resident_bytes > 0ull);
                expect(m.dispatch_transient_peak_bytes == expected_transient);
            }
        }
    };

    "fused_global_async_cap_and_live_snapshot"_test = [&] {
        auto &device = dc.device;
        auto stream = device.create_stream();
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
            [[nodiscard]] luisa::string_view name() const noexcept override { return "cap-probe"; }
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
                            $suspend("ev", coro_stage("luisa.test.cap.ev").read("p", p).blocking_async()
                                               .async_domain("luisa.test.cap.dom_ev"));
                        } $else {
                            $suspend("od", coro_stage("luisa.test.cap.od").read("p", p).blocking_async()
                                               .async_domain("luisa.test.cap.dom_od"));
                        };
                        val = p + 3u;
                    };
                    if (use_spawn) {
                        $await { $async("cap_child") { body(); }; };
                    } else {
                        body();
                    }
                    out.write(tid, val);
                };
                CapCounts counts{};
                counts.expected_slots = cap_limit;
                FusedCoroSchedulerConfig cfg;
                cfg.thread_count = 16u;
                cfg.child_frame_capacity = 5u;
                cfg.execution_block_size = 32u;
                cfg.max_async_in_flight_batches = cap_limit;
                FusedCoroScheduler fused{device, coro, cfg};
                fused.register_extension_handler(
                    stream,
                    [&](WavefrontCoroExtensionPrepareContext &,
                        const WavefrontCoroExtensionStage &stage)
                        -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                        if (!stage.extension) { return nullptr; }
                        if (stage.extension->schema() == "luisa.test.cap.ev") {
                            return luisa::make_unique<CapProbe>(counts, 0u);
                        }
                        if (stage.extension->schema() == "luisa.test.cap.od") {
                            return luisa::make_unique<CapProbe>(counts, 1u);
                        }
                        return nullptr;
                    });
                std::vector<uint> got(N, 0u);
                stream << out_buf.copy_from(got.data()) << synchronize();
                stream << fused(out_buf).dispatch(N) << out_buf.copy_to(got.data()) << synchronize();
                expect(counts.peak == cap_limit);
                expect(counts.invalid_snapshots == 0u);
                expect(counts.collisions == 0u);
                expect(counts.submitted == counts.published);
                for (uint t = 0u; t < N; ++t) { expect(got[t] == 2u * (t + 10u) + 3u); }
            }
        }
    };

    "fused_shared_spill_tail_loop_fanin"_test = [&] {
        // Loop with two conditional extension cuts: entry and both resume
        // continuations fan into the same two extension cut tokens, exercising
        // shared post-step spill tail deduplication across multiple rounds.
        auto &device = dc.device;
        auto stream = device.create_stream();
        constexpr uint N = 96u;
        auto out_buf = device.create_buffer<uint>(N);

        Coroutine<void(Buffer<uint>, uint)> coro = [](BufferUInt out, UInt miss_mask) {
            UInt tid = dispatch_id().x;
            UInt acc = tid + 1u;
            UInt step = 0u;
            $while (step < 3u) {
                UInt bit = (miss_mask >> step) & 1u;
                $if ((bit != 0u) & (((tid + step) & 1u) == 0u)) {
                    $suspend("fanin_a", coro_stage("luisa.test.fanin.a")
                                            .read_write("val", acc)
                                            .blocking_async());
                };
                $if ((bit != 0u) & (((tid + step) & 1u) == 1u)) {
                    $suspend("fanin_b", coro_stage("luisa.test.fanin.b")
                                            .read_write("val", acc)
                                            .blocking_async());
                };
                acc = acc + (step + 1u);
                step = step + 1u;
            };
            out.write(tid, acc);
        };

        auto stats_a = std::make_shared<AsyncOpStats>();
        auto stats_b = std::make_shared<AsyncOpStats>();
        FusedCoroScheduler fused{
            device, coro,
            FusedCoroSchedulerConfig{
                .thread_count = 32u,
                .execution_block_size = 32u,
                .report_stats = true}};
        fused.register_extension_handler(
            stream,
            [&](WavefrontCoroExtensionPrepareContext &ctx,
                const WavefrontCoroExtensionStage &stage)
                -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                if (!stage.extension) { return nullptr; }
                if (stage.extension->schema() == "luisa.test.fanin.a") {
                    return luisa::make_unique<DeferredFilteredAsyncAddHandler>(
                        "fanin-a", 10u, false, ctx, stage, stats_a);
                }
                if (stage.extension->schema() == "luisa.test.fanin.b") {
                    return luisa::make_unique<DeferredFilteredAsyncAddHandler>(
                        "fanin-b", 100u, false, ctx, stage, stats_b);
                }
                return nullptr;
            });
        fused.finalize();
        expect(fused.uses_cut_runtime());
        // 3 utility (non-filtered) + 1 unified Domain-0 = 4.
        expect(fused.compiled_shader_count() == 4u);
        // Both fan-in targets (fanin_a and fanin_b) have 3 incoming cut edges each
        // (entry + two resume continuations) with distinct per-boundary queues;
        // routed shared spill-tail writeback must merge both groups (6 edges -> 2 tails, 4 saved).
        expect(fused.shared_spill_tail_group_count() == 2u)
            << "groups=" << fused.shared_spill_tail_group_count();
        expect(fused.shared_spill_tail_edge_count() == 6u)
            << "edges=" << fused.shared_spill_tail_edge_count();
        expect(fused.shared_spill_tail_saved_edges() == 4u)
            << "saved=" << fused.shared_spill_tail_saved_edges();

        // Resident pass: 0 spills, 0 extensions.
        std::vector<uint> got(N, 0u);
        stream << out_buf.copy_from(got.data()) << synchronize();
        stream << fused(out_buf, 0u).dispatch(N) << out_buf.copy_to(got.data()) << synchronize();
        expect(fused.last_dispatch_stats().cut_spills == 0u);
        expect(fused.last_dispatch_stats().extension_count == 0u);
        for (uint t = 0u; t < N; ++t) {
            expect(got[t] == t + 1u + 1u + 2u + 3u);
        }

        // All 3 loop rounds trigger alternating A/B cuts per lane.
        std::fill(got.begin(), got.end(), 0u);
        stream << out_buf.copy_from(got.data()) << synchronize();
        stream << fused(out_buf, 7u).dispatch(N) << out_buf.copy_to(got.data()) << synchronize();
        expect(fused.last_dispatch_stats().cut_spills == N);
        expect(fused.last_dispatch_stats().extension_count == 3u * N);
        for (uint t = 0u; t < N; ++t) {
            uint exp_v = t + 1u;
            for (uint s = 0u; s < 3u; ++s) {
                exp_v += (((t + s) & 1u) == 0u) ? 10u : 100u;
                exp_v += (s + 1u);
            }
            expect(got[t] == exp_v);
        }
    };

    "fused_narrow_cache_resume_priority_and_filtered_zero_streak_no_livelock"_test = [&] {
        // Regression test for narrow-cache filtered_advance thrashing:
        // 64 lanes across 16 distinct pages with a 4-page resident cache and a
        // non-deferred blocking_async handler (defer_while_other_queues_nonempty() == false).
        // Each lane needs its page resident to complete; when the handler loads 4 pages
        // and splits 16 ready lanes into resume_q vs 48 unready lanes back into retry_q,
        // FusedCoroScheduler MUST drain resume_q BEFORE running retry_q again so the
        // 4 newly loaded pages are consumed instead of immediately evicted!
        // Also verifies the filtered_zero_streak >= 2 escape hatch guarantees progress
        // if an advance filter returns 0 ready lanes twice in a row.
        auto &device = dc.device;
        auto stream = device.create_stream();
        constexpr uint N = 64u;
        constexpr uint num_pages = 16u;
        constexpr uint cache_cap = 4u;
        auto page_table = device.create_buffer<uint>(num_pages);
        auto out_buf = device.create_buffer<uint>(N);

        struct SharedNarrowCache {
            uint num_pages;
            uint cache_cap;
            uint zero_rounds_left;
            uint next_group{0u};
            uint publish_calls{0u};
            uint progress_notifications{0u};
            uint64_t max_consumer_seq{0u};
            luisa::vector<uint> host_table;
            luisa::vector<WavefrontCoroAsyncBatchTicket> pending;

            SharedNarrowCache(uint num_p, uint cap, uint force_zero)
                : num_pages{num_p}, cache_cap{cap}, zero_rounds_left{force_zero},
                  host_table(num_p, 0u) {}
        };

        struct NarrowCacheHandler final : public WavefrontCoroSchedulerExtensionHandler {
            BufferView<uint> _page_table;
            std::shared_ptr<SharedNarrowCache> _shared;
            Shader1D<ByteBuffer, Buffer<uint>, Buffer<uint>, Buffer<uint>, uint, uint> _filter_shader;

            NarrowCacheHandler(BufferView<uint> pt, std::shared_ptr<SharedNarrowCache> shared,
                               WavefrontCoroExtensionPrepareContext &ctx,
                               const WavefrontCoroExtensionStage &stage)
                : _page_table{pt}, _shared{std::move(shared)} {
                auto *desc = &ctx.frame_desc;
                auto *page_bind = &stage.binding("page");
                const auto raw_fields = page_bind->reconstruct_slots();
                luisa::vector<size_t> fields{raw_fields.begin(), raw_fields.end()};
                const uint num_p = _shared->num_pages;
                Kernel1D fk = [desc, page_bind, fields = std::move(fields), num_p,
                               layout = ctx.frame_layout, soa = ctx.global_memory_soa](
                                  ByteBufferVar storage, BufferUInt indices,
                                  BufferUInt table, BufferUInt flags,
                                  UInt capacity, UInt count) {
                    auto x = dispatch_x();
                    $if (x >= count) { $return(); };
                    auto slot = indices.read(x);
                    auto frame = CoroFrame::create(desc);
                    if (layout.has_runtime_capacity()) {
                        coro_frame_load_into(frame, storage, slot, capacity, layout, soa,
                                             luisa::span{fields}, false, false);
                    } else {
                        coro_frame_load_into(frame, storage, slot, layout, soa,
                                             luisa::span{fields}, false, false);
                    }
                    UInt p = page_bind->read<uint>(frame);
                    UInt r = def(0u);
                    $if (p < num_p) {
                        r = ite(table.read(p) != 0u, 1u, 0u);
                    };
                    flags.write(x, r);
                };
                _filter_shader = ctx.device.compile(fk);
            }

            [[nodiscard]] luisa::string_view name() const noexcept override { return "narrow-cache"; }
            [[nodiscard]] WavefrontCoroExtensionExecution execution() const noexcept override {
                return WavefrontCoroExtensionExecution::blocking_async;
            }
            [[nodiscard]] bool defer_while_other_queues_nonempty() const noexcept override {
                return false;
            }
            [[nodiscard]] bool supports_command_list() const noexcept override { return true; }
            [[nodiscard]] bool supports_filtered_advance() const noexcept override { return true; }
            [[nodiscard]] uint max_async_in_flight_batches() const noexcept override { return 1u; }
            void on_async_scheduler_progress(const WavefrontCoroSchedulerSnapshot &snap,
                                             bool) noexcept override {
                ++_shared->progress_notifications;
                _shared->max_consumer_seq =
                    std::max(_shared->max_consumer_seq, snap.async_consumer_dispatch_seq);
            }
            [[nodiscard]] bool submit_async(const WavefrontCoroExtensionDispatchContext &ctx) noexcept override {
                _shared->max_consumer_seq =
                    std::max(_shared->max_consumer_seq, ctx.scheduler_snapshot.async_consumer_dispatch_seq);
                _shared->pending.push_back(ctx.async_ticket);
                return true;
            }
            [[nodiscard]] bool poll_async_ready(WavefrontCoroAsyncBatchTicket &out_ticket) noexcept override {
                if (_shared->pending.empty()) { return false; }
                out_ticket = _shared->pending.front();
                return true;
            }
            [[nodiscard]] bool wait_async_any(WavefrontCoroAsyncBatchTicket &out_ticket) noexcept override {
                return poll_async_ready(out_ticket);
            }
            void publish_async(const WavefrontCoroAsyncPublishContext &ctx) noexcept override {
                auto it = std::find(_shared->pending.begin(), _shared->pending.end(), ctx.async_ticket);
                if (it != _shared->pending.end()) {
                    _shared->pending.erase(it);
                }
                ++_shared->publish_calls;
                std::fill(_shared->host_table.begin(), _shared->host_table.end(), 0u);
                if (_shared->zero_rounds_left > 0u) {
                    --_shared->zero_rounds_left;
                    // Leave page table empty to force filtered_zero_streak!
                } else {
                    const uint base =
                        (_shared->next_group % (_shared->num_pages / _shared->cache_cap)) *
                        _shared->cache_cap;
                    for (uint k = 0u; k < _shared->cache_cap; ++k) {
                        _shared->host_table[base + k] = (base + k) + 1000u;
                    }
                    ++_shared->next_group;
                }
                ctx.command_list << _page_table.copy_from(_shared->host_table.data());
            }
            void encode_advance_filter(const WavefrontCoroAdvanceFilterContext &ctx) noexcept override {
                ctx.command_list << _filter_shader(
                                        ctx.frame_buffer, ctx.frame_indices,
                                        _page_table, ctx.ready_flags,
                                        ctx.frame_capacity, ctx.frame_count)
                                        .dispatch(ctx.frame_count);
            }
        };

        Coroutine<void(Buffer<uint>, Buffer<uint>)> coro = [num_pages](BufferUInt table, BufferUInt out) {
            UInt tid = dispatch_id().x;
            UInt page = tid % num_pages;
            UInt val = 0u;
            $loop {
                UInt v = table.read(page);
                $if (v != 0u) {
                    val = v;
                    $break;
                };
                $suspend("narrow_wait",
                         coro_stage("luisa.test.narrow_cache")
                             .read("page", page)
                             .blocking_async()
                             .async_domain("luisa.test.narrow_cache"));
            };
            out.write(tid, val + tid);
        };

        for (uint force_zero : {0u, 2u}) {
            std::vector<uint> zeros(num_pages, 0u);
            std::vector<uint> got(N, 0u);
            stream << page_table.copy_from(zeros.data())
                   << out_buf.copy_from(got.data())
                   << synchronize();
            auto shared = std::make_shared<SharedNarrowCache>(num_pages, cache_cap, force_zero);
            FusedCoroScheduler fused{
                device, coro,
                FusedCoroSchedulerConfig{
                    .thread_count = N,
                    .execution_block_size = 32u,
                    .report_stats = true}};
            fused.register_extension_handler(
                stream,
                [&](WavefrontCoroExtensionPrepareContext &ctx,
                    const WavefrontCoroExtensionStage &stage)
                    -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                    if (stage.extension && stage.extension->schema() == "luisa.test.narrow_cache") {
                        return luisa::make_unique<NarrowCacheHandler>(
                            page_table.view(), shared, ctx, stage);
                    }
                    return nullptr;
                });
            stream << fused(page_table, out_buf).dispatch(N)
                   << out_buf.copy_to(got.data())
                   << synchronize();
            // Must finish in exact publish rounds (4 groups + force_zero),
            // NOT livelock evicting freshly loaded pages before resume consumes them!
            expect(shared->publish_calls == (force_zero == 0u ? 4u : 6u))
                << "force_zero=" << force_zero << " publish_calls=" << shared->publish_calls;
            expect(shared->max_consumer_seq >= 1u);
            for (uint t = 0u; t < N; ++t) {
                const uint page = t % num_pages;
                expect(got[t] == (page + 1000u) + t) << "t=" << t << " got=" << got[t];
            }
        }
    };

    "fused_sync_five_texture_narrow_cache_no_livelock"_test = [&] {
        // Synchronous multi-texture narrow-cache thrash reproduction:
        // 90 lanes = 10 equal-demand tiles * 9 lanes/tile, each lane reads 5 distinct
        // textures (restarting from texture 0 on any miss) with cache cap=10 (fits at
        // most 2 complete tiles). The synchronous handler uses adversarial FIFO eviction
        // and lowest-source-first single-tile admission when full (which livelocks
        // indefinitely if all 90 lanes are serviced together). FusedCoroScheduler's
        // zero-progress LIFO focus-slice backoff must still complete every lane cleanly.
        auto &device = dc.device;
        auto stream = device.create_stream();
        constexpr uint num_tiles = 10u;
        constexpr uint lanes_per_tile = 9u;
        constexpr uint num_tex = 5u;
        constexpr uint N = num_tiles * lanes_per_tile;
        constexpr uint total_pages = num_tiles * num_tex;
        constexpr uint cache_cap = 10u;

        auto page_table = device.create_buffer<uint>(total_pages);
        auto out_buf = device.create_buffer<uint>(N);
        auto demand_buf = device.create_buffer<uint>(total_pages);

        struct SharedSyncFiveTexCache {
            uint total_pages;
            uint cache_cap;
            uint num_tiles;
            uint dispatch_calls{0u};
            uint min_batch_seen{0xffffffffu};
            uint evictions{0u};
            uint fifo_cursor{0u};
            luisa::vector<uint> host_slots;
            luisa::vector<uint> host_table;
            luisa::vector<uint> host_demand;

            SharedSyncFiveTexCache(uint tp, uint cap, uint nt)
                : total_pages{tp}, cache_cap{cap}, num_tiles{nt},
                  host_slots(cap, 0xffffffffu), host_table(tp, 0u), host_demand(tp, 0u) {}
        };

        struct SyncFiveTexHandler final : public WavefrontCoroSchedulerExtensionHandler {
            BufferView<uint> _page_table;
            BufferView<uint> _demand_buf;
            std::shared_ptr<SharedSyncFiveTexCache> _shared;
            Shader1D<ByteBuffer, Buffer<uint>, Buffer<uint>, uint, uint> _collect_shader;
            Shader1D<ByteBuffer, Buffer<uint>, Buffer<uint>, Buffer<uint>, uint, uint> _filter_shader;

            SyncFiveTexHandler(BufferView<uint> pt, BufferView<uint> dem,
                               std::shared_ptr<SharedSyncFiveTexCache> shared,
                               WavefrontCoroExtensionPrepareContext &ctx,
                               const WavefrontCoroExtensionStage &stage)
                : _page_table{pt}, _demand_buf{dem}, _shared{std::move(shared)} {
                auto *desc = &ctx.frame_desc;
                auto *page_bind = &stage.binding("page");
                const auto raw_fields = page_bind->reconstruct_slots();
                luisa::vector<size_t> fields{raw_fields.begin(), raw_fields.end()};
                const uint tp = _shared->total_pages;
                auto emit_page = [desc, page_bind, fields, layout = ctx.frame_layout,
                                  soa = ctx.global_memory_soa](
                                     const ByteBufferVar &storage, const UInt &slot,
                                     const UInt &capacity) noexcept -> UInt {
                    auto frame = CoroFrame::create(desc);
                    if (layout.has_runtime_capacity()) {
                        coro_frame_load_into(frame, storage, slot, capacity, layout, soa,
                                             luisa::span{fields}, false, false);
                    } else {
                        coro_frame_load_into(frame, storage, slot, layout, soa,
                                             luisa::span{fields}, false, false);
                    }
                    return page_bind->read<uint>(frame);
                };
                Kernel1D ck = [emit_page, tp](ByteBufferVar storage, BufferUInt indices,
                                              BufferUInt demand, UInt capacity, UInt count) {
                    auto x = dispatch_x();
                    $if (x >= count) { $return(); };
                    auto p = emit_page(storage, indices.read(x), capacity);
                    $if (p < tp) {
                        static_cast<void>(demand.atomic(p).fetch_add(1u));
                    };
                };
                Kernel1D fk = [emit_page, tp](ByteBufferVar storage, BufferUInt indices,
                                              BufferUInt table, BufferUInt flags,
                                              UInt capacity, UInt count) {
                    auto x = dispatch_x();
                    $if (x >= count) { $return(); };
                    auto p = emit_page(storage, indices.read(x), capacity);
                    UInt r = def(0u);
                    $if (p < tp) {
                        r = ite(table.read(p) != 0u, 1u, 0u);
                    };
                    flags.write(x, r);
                };
                _collect_shader = ctx.device.compile(ck);
                _filter_shader = ctx.device.compile(fk);
            }

            [[nodiscard]] luisa::string_view name() const noexcept override { return "sync-5tex"; }
            [[nodiscard]] WavefrontCoroExtensionExecution execution() const noexcept override {
                return WavefrontCoroExtensionExecution::stage;
            }
            [[nodiscard]] bool defer_while_other_queues_nonempty() const noexcept override {
                return true;
            }
            [[nodiscard]] bool prefer_deferred_entry_drain() const noexcept override {
                return true;
            }
            [[nodiscard]] bool supports_command_list() const noexcept override { return true; }
            [[nodiscard]] bool supports_filtered_advance() const noexcept override { return true; }

            void dispatch(const WavefrontCoroExtensionDispatchContext &ctx) noexcept override {
                ++_shared->dispatch_calls;
                _shared->min_batch_seen = std::min(_shared->min_batch_seen, ctx.frame_count);
                std::fill(_shared->host_demand.begin(), _shared->host_demand.end(), 0u);
                CommandList local_cmd;
                CommandList &cmd = ctx.command_list != nullptr ? *ctx.command_list : local_cmd;
                cmd << _demand_buf.copy_from(_shared->host_demand.data())
                    << _collect_shader(ctx.frame_buffer, ctx.frame_indices, _demand_buf,
                                       ctx.frame_capacity, ctx.frame_count)
                           .dispatch(ctx.frame_count)
                    << _demand_buf.copy_to(_shared->host_demand.data());
                ctx.stream << cmd.commit() << synchronize();

                // Adversarial admission: highest demand, tie-breaking by LOWEST source_index
                // (breadth-first), loading 1 page when full and evicting FIFO.
                uint best_page = 0xffffffffu;
                uint best_dem = 0u;
                for (uint p = 0u; p < _shared->total_pages; ++p) {
                    if (_shared->host_table[p] != 0u) { continue; }
                    const uint d = _shared->host_demand[p];
                    if (d > best_dem) {
                        best_dem = d;
                        best_page = p;
                    }
                }
                if (best_page != 0xffffffffu) {
                    const uint slot = _shared->fifo_cursor % _shared->cache_cap;
                    ++_shared->fifo_cursor;
                    if (_shared->host_slots[slot] != 0xffffffffu) {
                        _shared->host_table[_shared->host_slots[slot]] = 0u;
                        ++_shared->evictions;
                    }
                    _shared->host_slots[slot] = best_page;
                    _shared->host_table[best_page] = best_page + 100u;
                    ctx.stream << _page_table.copy_from(_shared->host_table.data()) << synchronize();
                }
            }

            void encode_advance_filter(const WavefrontCoroAdvanceFilterContext &ctx) noexcept override {
                ctx.command_list << _filter_shader(
                                        ctx.frame_buffer, ctx.frame_indices,
                                        _page_table, ctx.ready_flags,
                                        ctx.frame_capacity, ctx.frame_count)
                                        .dispatch(ctx.frame_count);
            }
        };

        Coroutine<void(Buffer<uint>, Buffer<uint>)> coro = [num_tiles, num_tex](
                                                               BufferUInt table, BufferUInt out) {
            UInt tid = dispatch_id().x;
            UInt tile = tid % num_tiles;
            UInt sum = 0u;
            $loop {
                UInt acc = 0u;
                UInt miss_page = 0xffffffffu;
                for (uint k = 0u; k < num_tex; ++k) {
                    $if (miss_page == 0xffffffffu) {
                        UInt p = tile + k * num_tiles;
                        UInt v = table.read(p);
                        $if (v == 0u) {
                            miss_page = p;
                        } $else {
                            acc = acc + v;
                        };
                    };
                }
                $if (miss_page == 0xffffffffu) {
                    sum = acc;
                    $break;
                };
                $suspend("sync_5tex_wait",
                         coro_stage("luisa.test.sync_5tex")
                             .read("page", miss_page));
            };
            out.write(tid, sum + tid);
        };

        std::vector<uint> zeros(total_pages, 0u);
        std::vector<uint> got(N, 0u);
        stream << page_table.copy_from(zeros.data())
               << out_buf.copy_from(got.data())
               << synchronize();
        auto shared = std::make_shared<SharedSyncFiveTexCache>(total_pages, cache_cap, num_tiles);
        FusedCoroScheduler fused{
            device, coro,
            FusedCoroSchedulerConfig{
                .thread_count = N,
                .execution_block_size = 32u,
                .report_stats = true}};
        fused.register_extension_handler(
            stream,
            [&](WavefrontCoroExtensionPrepareContext &ctx,
                const WavefrontCoroExtensionStage &stage)
                -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                if (stage.extension && stage.extension->schema() == "luisa.test.sync_5tex") {
                    return luisa::make_unique<SyncFiveTexHandler>(
                        page_table.view(), demand_buf.view(), shared, ctx, stage);
                }
                return nullptr;
            });
        stream << fused(page_table, out_buf).dispatch(N)
               << out_buf.copy_to(got.data())
               << synchronize();

        expect(shared->evictions > 0u);
        expect(shared->dispatch_calls < 500u) << "dispatch_calls=" << shared->dispatch_calls;
        for (uint t = 0u; t < N; ++t) {
            const uint tile = t % num_tiles;
            uint expected = t;
            for (uint k = 0u; k < num_tex; ++k) {
                expected += (tile + k * num_tiles) + 100u;
            }
            expect(got[t] == expected) << "t=" << t << " got=" << got[t] << " exp=" << expected;
        }
    };

    "fused_shared_spill_tail_distinct_source_handlers"_test = [&] {
        // Multi-source fan-in counterexample: multiple distinct predecessor
        // continuations target the exact same suspension token and spill field
        // set, yet each boundary binds a distinct handler with a distinct
        // observable delta. Shared spill-tail hoisting MUST merge the frame-store
        // body while routing each source to its own queue and handler.
        auto &device = dc.device;
        auto stream = device.create_stream();
        constexpr uint N = 96u;
        auto out_buf = device.create_buffer<uint>(N);

        Coroutine<void(Buffer<uint>)> coro = [](BufferUInt out) {
            UInt tid = dispatch_id().x;
            UInt acc = tid + 1u;
            UInt step = 0u;
            $while (step < 3u) {
                // Step 0 hits shared_wait from entry (from_index == 0);
                // Step 1/2 alternate through branch_a / branch_b before hitting
                // shared_wait again, giving >= 3 distinct source boundaries into
                // the same `shared_wait` continuation token.
                $if (step == 1u) {
                    $suspend("branch_a", coro_stage("luisa.test.route.branch_a")
                                             .read_write("val", acc));
                };
                $if (step == 2u) {
                    $suspend("branch_b", coro_stage("luisa.test.route.branch_b")
                                             .read_write("val", acc));
                };
                $suspend("shared_wait", coro_stage("luisa.test.route.shared")
                                            .read_write("val", acc));
                step = step + 1u;
            };
            out.write(tid, acc);
        };

        // Single-source baseline check: confirm single-source cuts do NOT report
        // multi-source sharing.
        {
            Coroutine<void(Buffer<uint>)> single_coro = [](BufferUInt out) {
                UInt tid = dispatch_id().x;
                UInt v = tid + 1u;
                $suspend("only_wait", coro_stage("luisa.test.route.single").read_write("val", v));
                out.write(tid, v);
            };
            auto st = std::make_shared<AsyncOpStats>();
            FusedCoroScheduler single_fused{
                device, single_coro,
                FusedCoroSchedulerConfig{.thread_count = 32u, .execution_block_size = 32u}};
            single_fused.register_extension_handler(
                stream,
                [&](WavefrontCoroExtensionPrepareContext &ctx,
                    const WavefrontCoroExtensionStage &stage)
                    -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                    if (stage.extension && stage.extension->schema() == "luisa.test.route.single") {
                        return luisa::make_unique<DeferredFilteredAsyncAddHandler>(
                            "single", 5u, false, ctx, stage, st);
                    }
                    return nullptr;
                });
            single_fused.finalize();
            expect(single_fused.shared_spill_tail_group_count() == 0u);
            expect(single_fused.shared_spill_tail_edge_count() == 0u);
            expect(single_fused.shared_spill_tail_saved_edges() == 0u);
        }

        // Distinct handlers per source continuation into `shared_wait`:
        // from_index == 0 -> +10, from branch_a -> +200, from branch_b -> +3000,
        // from shared_wait self-loop (if any) -> +40000.
        const auto *node_a = coro.graph().node_by_name("branch_a");
        const auto *node_b = coro.graph().node_by_name("branch_b");
        expect(node_a != nullptr && node_b != nullptr);
        const size_t idx_a = node_a->index;
        const size_t idx_b = node_b->index;

        auto st_branch_a = std::make_shared<AsyncOpStats>();
        auto st_branch_b = std::make_shared<AsyncOpStats>();
        auto st_shared_entry = std::make_shared<AsyncOpStats>();
        auto st_shared_a = std::make_shared<AsyncOpStats>();
        auto st_shared_b = std::make_shared<AsyncOpStats>();
        auto st_shared_other = std::make_shared<AsyncOpStats>();

        FusedCoroScheduler fused{
            device, coro,
            FusedCoroSchedulerConfig{.thread_count = 32u, .execution_block_size = 32u}};
        fused.register_extension_handler(
            stream,
            [&](WavefrontCoroExtensionPrepareContext &ctx,
                const WavefrontCoroExtensionStage &stage)
                -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                if (!stage.extension) { return nullptr; }
                const auto schema = stage.extension->schema();
                if (schema == "luisa.test.route.branch_a") {
                    return luisa::make_unique<DeferredFilteredAsyncAddHandler>(
                        "br-a", 1u, false, ctx, stage, st_branch_a);
                }
                if (schema == "luisa.test.route.branch_b") {
                    return luisa::make_unique<DeferredFilteredAsyncAddHandler>(
                        "br-b", 2u, false, ctx, stage, st_branch_b);
                }
                if (schema == "luisa.test.route.shared") {
                    const size_t from_i = stage.boundary->from_index;
                    if (from_i == 0u) {
                        return luisa::make_unique<DeferredFilteredAsyncAddHandler>(
                            "sh-entry", 10u, false, ctx, stage, st_shared_entry);
                    }
                    if (from_i == idx_a) {
                        return luisa::make_unique<DeferredFilteredAsyncAddHandler>(
                            "sh-from-a", 200u, false, ctx, stage, st_shared_a);
                    }
                    if (from_i == idx_b) {
                        return luisa::make_unique<DeferredFilteredAsyncAddHandler>(
                            "sh-from-b", 3000u, false, ctx, stage, st_shared_b);
                    }
                    return luisa::make_unique<DeferredFilteredAsyncAddHandler>(
                        "sh-other", 40000u, false, ctx, stage, st_shared_other);
                }
                return nullptr;
            });
        fused.finalize();
        expect(fused.uses_cut_runtime());
        // `shared_wait` has >= 3 distinct incoming boundaries with identical spill fields
        // and distinct per-boundary queues/handlers -> must share the spill-store tail.
        expect(fused.shared_spill_tail_group_count() >= 1u)
            << "groups=" << fused.shared_spill_tail_group_count();
        expect(fused.shared_spill_tail_edge_count() >= 3u)
            << "edges=" << fused.shared_spill_tail_edge_count();
        expect(fused.shared_spill_tail_saved_edges() >= 2u)
            << "saved=" << fused.shared_spill_tail_saved_edges();

        std::vector<uint> got(N, 0u);
        stream << out_buf.copy_from(got.data()) << synchronize();
        stream << fused(out_buf).dispatch(N) << out_buf.copy_to(got.data()) << synchronize();

        // Each lane traverses:
        //   step 0: entry -> shared_wait (+10)
        //   step 1: shared_wait -> branch_a (+1) -> shared_wait (+200)
        //   step 2: shared_wait -> branch_b (+2) -> shared_wait (+3000)
        // Total delta = 10 + 1 + 200 + 2 + 3000 = 3213.
        expect(st_shared_entry->submit_visits == N);
        expect(st_shared_a->submit_visits == N);
        expect(st_shared_b->submit_visits == N);
        expect(st_shared_other->submit_visits == 0u);
        for (uint t = 0u; t < N; ++t) {
            expect(got[t] == (t + 1u) + 3213u) << "t=" << t << " got=" << got[t];
        }
    };

    "coro_async_transient_peak_transversal_matching"_test = [&] {
        // Overlapping multi-domain async quotas:
        // Frame pools: 0(256B -> {A,B}), 1(128B -> {A,B}), 2(64B -> {A,B}), 3(32B -> {C}).
        // Async domain caps: {A:1, B:1, C:1}, global cap = 3.
        // At most 2 of {0,1,2} can occupy {A,B}, leaving slot C for pool 3 -> 256+128+32 = 416
        // (naive multi-domain bypass over-reports 256+128+64 = 448).
        namespace cdetail = luisa::compute::coro::detail;
        using cdetail::CoroAsyncTransientStageInfo;
        const std::array<CoroAsyncTransientStageInfo, 7u> stages = {{
            {.frame_domain_id = 0u, .domain_buffer_bytes = 256ull, .async_domain_index = 0u},
            {.frame_domain_id = 0u, .domain_buffer_bytes = 256ull, .async_domain_index = 1u},
            {.frame_domain_id = 1u, .domain_buffer_bytes = 128ull, .async_domain_index = 0u},
            {.frame_domain_id = 1u, .domain_buffer_bytes = 128ull, .async_domain_index = 1u},
            {.frame_domain_id = 2u, .domain_buffer_bytes = 64ull, .async_domain_index = 0u},
            {.frame_domain_id = 2u, .domain_buffer_bytes = 64ull, .async_domain_index = 1u},
            {.frame_domain_id = 3u, .domain_buffer_bytes = 32ull, .async_domain_index = 2u},
        }};
        const std::array<uint, 3u> caps = {1u, 1u, 1u};
        expect(cdetail::coro_compute_async_transient_peak_bytes(stages, caps, 3u) == 416ull);
        expect(cdetail::coro_compute_async_transient_peak_bytes(stages, caps, 2u) == 384ull);
        expect(cdetail::coro_compute_async_transient_peak_bytes(stages, caps, 1u) == 256ull);
        expect(cdetail::coro_compute_async_transient_peak_bytes(stages, caps, 0u) == 0ull);

        // Augmenting-path reassignment test:
        // Pool 0(500B -> {A,B}), Pool 1(400B -> {A}), Pool 2(300B -> {B}), caps={1,1}, global=2.
        // Pool 0 takes A first; Pool 1 only allows A -> must augment Pool 0 -> B so {0,1} = 900.
        const std::array<CoroAsyncTransientStageInfo, 4u> aug_stages = {{
            {.frame_domain_id = 0u, .domain_buffer_bytes = 500ull, .async_domain_index = 0u},
            {.frame_domain_id = 0u, .domain_buffer_bytes = 500ull, .async_domain_index = 1u},
            {.frame_domain_id = 1u, .domain_buffer_bytes = 400ull, .async_domain_index = 0u},
            {.frame_domain_id = 2u, .domain_buffer_bytes = 300ull, .async_domain_index = 1u},
        }};
        const std::array<uint, 2u> aug_caps = {1u, 1u};
        expect(cdetail::coro_compute_async_transient_peak_bytes(aug_stages, aug_caps, 2u) == 900ull);
    };

    "coro_scheduler_pre_allocation_memory_quote_exact"_test = [&] {
        // Verify that pre-allocation static quotes and pre-finalize
        // `planned_device_memory_usage()` match post-finalize `device_memory_usage()`
        // to the exact byte across Fused, Wavefront, PersistentThreads, and StateMachine.
        auto &device = dc.device;
        auto stream = device.create_stream();

        Coroutine<void(Buffer<uint>)> plain_coro = [](BufferUInt out) {
            UInt tid = dispatch_id().x;
            UInt v = tid * 3u + 1u;
            $suspend("s1");
            out.write(tid, v + 7u);
        };

        // 1. StateMachine & PersistentThreads & 0-cut Fused & plain Wavefront.
        {
            const auto sm_quote =
                StateMachineCoroScheduler<Buffer<uint>>::quote_device_memory(plain_coro);
            StateMachineCoroScheduler sm{device, plain_coro};
            expect(sm_quote == sm.planned_device_memory_usage());
            expect(sm.planned_device_memory_usage() == sm.device_memory_usage());
            expect(sm_quote == CoroSchedulerDeviceMemoryUsage{});

            PersistentThreadsCoroSchedulerConfig pcfg;
            pcfg.thread_count = 64u;
            pcfg.block_size = 32u;
            pcfg.global_memory_frames = true;
            const auto pt_quote =
                PersistentThreadsCoroScheduler<Buffer<uint>>::quote_device_memory(plain_coro, pcfg);
            PersistentThreadsCoroScheduler pt{device, plain_coro, pcfg};
            expect(pt_quote == pt.planned_device_memory_usage());
            expect(pt.planned_device_memory_usage() == pt.device_memory_usage());

            FusedCoroSchedulerConfig fcfg;
            fcfg.thread_count = 64u;
            fcfg.execution_block_size = 32u;
            const auto fq0 =
                FusedCoroScheduler<Buffer<uint>>::quote_device_memory(plain_coro, fcfg);
            FusedCoroScheduler f0{device, plain_coro, fcfg};
            expect(fq0 == f0.planned_device_memory_usage());
            expect(f0.planned_device_memory_usage() == f0.device_memory_usage());
            expect(fq0 == CoroSchedulerDeviceMemoryUsage{});

            WavefrontCoroSchedulerConfig wcfg;
            wcfg.thread_count = 64u;
            wcfg.execution_block_size = 32u;
            const auto wq =
                WavefrontCoroScheduler<Buffer<uint>>::quote_device_memory(device, plain_coro, wcfg);
            WavefrontCoroScheduler wf{device, plain_coro, wcfg};
            expect(wq == wf.planned_device_memory_usage());
            expect(wf.planned_device_memory_usage() == wf.device_memory_usage());
            expect(wq.frame_bytes > 0ull && wq.other_resident_bytes > 0ull);
        }

        // 2. Multi-domain $await + extension + filtered advance + blocking async:
        //    quote_device_memory == pre-finalize planned_device_memory_usage == post-finalize device_memory_usage.
        Coroutine<void(Buffer<uint>)> spawn_ext_coro = [](BufferUInt out) {
            UInt tid = dispatch_id().x;
            UInt d0_v = tid + 5u;
            $suspend("d0_ext",
                     coro_stage("luisa.test.quote.d0")
                         .read_write("val", d0_v)
                         .blocking_async()
                         .async_domain("luisa.test.quote.dom_a"));
            UInt c_res = 0u;
            $await {
                $async("quote_child") {
                    UInt cv = d0_v * 2u;
                    $suspend("child_ext",
                             coro_stage("luisa.test.quote.child")
                                 .read_write("val", cv)
                                 .blocking_async()
                                 .async_domain("luisa.test.quote.dom_b"));
                    c_res = cv + 1u;
                };
            };
            out.write(tid, d0_v + c_res);
        };

        // Fused: pre-finalize device_memory_usage() is 0, planned_device_memory_usage() and
        // static quote_device_memory() both match post-finalize device_memory_usage() to the byte!
        for (bool filtered : {false, true}) {
            auto stats = std::make_shared<AsyncOpStats>();
            FusedCoroSchedulerConfig fcfg;
            fcfg.thread_count = 48u;
            fcfg.child_frame_capacity = 16u;
            fcfg.execution_block_size = 32u;
            fcfg.max_async_in_flight_batches = 2u;
            const auto static_q = FusedCoroScheduler<Buffer<uint>>::quote_device_memory(
                spawn_ext_coro, fcfg, true, filtered, false);
            FusedCoroScheduler fused{device, spawn_ext_coro, fcfg};
            expect(fused.device_memory_usage() == CoroSchedulerDeviceMemoryUsage{});
            expect(fused.planned_device_memory_usage() == CoroSchedulerDeviceMemoryUsage{});
            fused.register_extension_handler(
                stream,
                [&](WavefrontCoroExtensionPrepareContext &ctx,
                    const WavefrontCoroExtensionStage &stage)
                    -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                    if (stage.extension &&
                        (stage.extension->schema() == "luisa.test.quote.d0" ||
                         stage.extension->schema() == "luisa.test.quote.child")) {
                        return luisa::make_unique<DeferredFilteredAsyncAddHandler>(
                            "q-fused", 1u, filtered, ctx, stage, stats);
                    }
                    return nullptr;
                });
            // Still zero real allocations before finalize(), exact planned quote!
            expect(fused.device_memory_usage() == CoroSchedulerDeviceMemoryUsage{});
            const auto pre_planned = fused.planned_device_memory_usage();
            expect(pre_planned == static_q);
            fused.finalize();
            const auto live = fused.device_memory_usage();
            expect(live == pre_planned);
            expect(live == fused.planned_device_memory_usage());
            expect(live.frame_bytes > 0ull && live.other_resident_bytes > 0ull);
            expect(live.dispatch_transient_peak_bytes == (48ull + 16ull) * sizeof(uint));
        }

        // A disabled or synchronous handler must override the static stage
        // hint. Exercise each domain individually alongside an unbound peer.
        for (bool root : {true, false}) {
            // Keep the active stage semantic. The other stage has no
            // side effect and can legally be ignored without a handler.
            Coroutine<void(Buffer<uint>)> partial = [root](BufferUInt out) {
                auto stage = [](const char *name, bool enabled, UInt &value) {
                    if (enabled) {
                        $suspend("bound", coro_stage(name).read_write("val", value).blocking_async());
                    } else {
                        $suspend("optional", coro_annotation(name).read("val", value));
                    }
                };
                const UInt tid = dispatch_id().x;
                UInt parent = tid + 5u;
                stage("luisa.test.quote.d0", root, parent);
                UInt result = 0u;
                $await {
                    $async("quote_child") {
                        UInt child = parent * 2u;
                        stage("luisa.test.quote.child", !root, child);
                        result = child + 1u;
                    };
                };
                out.write(tid, parent + result);
            };
            const auto name = root ? "luisa.test.quote.d0" : "luisa.test.quote.child";
            FusedCoroSchedulerConfig cfg;
            cfg.thread_count = 48u;
            cfg.child_frame_capacity = 16u;
            cfg.execution_block_size = 32u;
            using Fused = FusedCoroScheduler<Buffer<uint>>;
            const CoroExtensionMemoryBinding sync[]{{name}};
            const auto quote = Fused::quote_device_memory(
                partial, cfg, CoroExtensionMemoryBindings{sync});
            const auto disabled = Fused::quote_device_memory(
                partial, cfg, CoroExtensionMemoryBindings{});
            expect(disabled == CoroSchedulerDeviceMemoryUsage{});
            expect(quote.dispatch_transient_peak_bytes == 0ull);
            expect(quote.frame_bytes > 0ull);
            Fused synchronous{device, partial, cfg};
            auto visits = std::make_shared<uint>(0u);
            synchronous.register_extension_handler(
                stream, [&](WavefrontCoroExtensionPrepareContext &,
                            const WavefrontCoroExtensionStage &stage)
                            -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                    if (!stage.extension || stage.extension->schema() != name) { return nullptr; }
                    return luisa::make_unique<BeforeResumeObserveHandler>(visits);
                });
            expect(quote == synchronous.planned_device_memory_usage());
            synchronous.finalize();
            expect(quote == synchronous.device_memory_usage());
            Fused fused{device, partial, cfg};
            auto stats = std::make_shared<AsyncOpStats>();
            fused.register_extension_handler(
                stream, [&](WavefrontCoroExtensionPrepareContext &ctx,
                            const WavefrontCoroExtensionStage &stage)
                            -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                    if (!stage.extension || stage.extension->schema() != name) { return nullptr; }
                    return luisa::make_unique<DeferredFilteredAsyncAddHandler>(
                        "q-partial", 1u, false, ctx, stage, stats);
                });
            const CoroExtensionMemoryBinding async[]{{name, false, true}};
            const auto active = Fused::quote_device_memory(
                partial, cfg, CoroExtensionMemoryBindings{async});
            expect(active.frame_bytes == quote.frame_bytes);
            expect(active.other_resident_bytes == quote.other_resident_bytes);
            expect(active.dispatch_transient_peak_bytes ==
                   static_cast<uint64_t>(root ? 48u : 16u) * sizeof(uint));
            expect(active == fused.planned_device_memory_usage());
            fused.finalize();
            expect(active == fused.device_memory_usage());
        }

        // Wavefront: static quote_device_memory() and pre-finalize planned_device_memory_usage()
        // match post-finalize device_memory_usage() to the exact byte (including _advance_ready_flags)!
        struct FilterCase {
            uint child_capacity;
            bool root;
            bool child;
        };
        for (auto [capacity, root, child] : {FilterCase{16u, false, false},
                                             FilterCase{16u, true, true},
                                             FilterCase{96u, false, false},
                                             FilterCase{96u, true, false},
                                             FilterCase{96u, false, true},
                                             FilterCase{96u, true, true}}) {
            auto stats = std::make_shared<AsyncOpStats>();
            WavefrontCoroSchedulerConfig wcfg;
            wcfg.thread_count = 48u;
            wcfg.child_frame_capacity = capacity;
            wcfg.execution_block_size = 32u;
            wcfg.max_async_in_flight_batches = 2u;
            const auto static_q = WavefrontCoroScheduler<Buffer<uint>>::quote_device_memory(
                device, spawn_ext_coro, wcfg, root || child, false);
            WavefrontCoroScheduler wf{device, spawn_ext_coro, wcfg};
            wf.register_extension_handler(
                stream,
                [&](WavefrontCoroExtensionPrepareContext &ctx,
                    const WavefrontCoroExtensionStage &stage)
                    -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                    if (stage.extension &&
                        (stage.extension->schema() == "luisa.test.quote.d0" ||
                         stage.extension->schema() == "luisa.test.quote.child")) {
                        return luisa::make_unique<DeferredFilteredAsyncAddHandler>(
                            "q-wf", 1u, stage.extension->schema() == "luisa.test.quote.d0" ? root : child,
                            ctx, stage, stats);
                    }
                    return nullptr;
                });
            const auto pre_planned = wf.planned_device_memory_usage();
            // A static request assumes every extension filters. Only the
            // bound plan knows when the wider child never filters.
            auto conservative = pre_planned;
            if (root && !child && capacity > wcfg.thread_count) {
                conservative.other_resident_bytes +=
                    static_cast<uint64_t>(capacity - wcfg.thread_count) * sizeof(uint);
            }
            expect(conservative == static_q);
            const CoroExtensionMemoryBinding handlers[]{
                {"luisa.test.quote.d0", root, true}, {"luisa.test.quote.child", child, true}};
            const auto exact = WavefrontCoroScheduler<Buffer<uint>>::quote_device_memory(
                device, spawn_ext_coro, wcfg, CoroExtensionMemoryBindings{handlers});
            expect(exact == pre_planned);
            uint64_t frames = 0u;
            const auto &graph = spawn_ext_coro.graph();
            expect(graph.frame_domain_count() > 1u);
            for (const auto &domain : graph.frame_domains()) {
                const auto id = domain.domain_id;
                const auto &io = wf.frame_io_plan(id);
                expect(wf.domain_frame_capacity(id) == (id == 0u ? wcfg.thread_count : capacity));
                frames += wf.domain_frame_bytes(id);
                for (const auto &node : graph.nodes()) {
                    if (node.domain_id != id) { continue; }
                    const auto &desc = id == 0u ? spawn_ext_coro.frame() : domain.frame_desc;
                    for (auto field : io.input(node.index)) {
                        expect(field < desc.frame_field_count());
                    }
                    for (auto field : io.relocation(node.index)) {
                        expect(field < desc.frame_field_count());
                    }
                    for (auto target : node.targets) {
                        if (graph.node(target).domain_id != id) { continue; }
                        for (auto field : io.output(node.index, target)) {
                            expect(field < desc.frame_field_count());
                        }
                    }
                }
            }
            expect(frames == exact.frame_bytes);
            wf.finalize();
            const auto live = wf.device_memory_usage();
            expect(live == pre_planned);
            expect(live == wf.planned_device_memory_usage());
            expect(live.dispatch_transient_peak_bytes == static_cast<uint64_t>(capacity) * sizeof(uint));
        }
    };

    "wavefront_preallocation_respects_root_limit_in_shared_domain"_test = [&] {
        auto &device = dc.device;
        auto stream = device.create_stream();
        Coroutine<void(Buffer<uint>)> program = [](BufferUInt out) {
            UInt x = dispatch_id().x;
            UInt v = x + 5u;
            $suspend("root", coro_stage("test.quote.root")
                                 .read_write("val", v)
                                 .blocking_async()
                                 .async_domain("test.quote.shared"));
            UInt a = 0u, b = 0u;
            $await {
                $async("first") {
                    UInt u = v * 2u;
                    $suspend("read_a", coro_stage("test.quote.first")
                                           .read_write("val", u)
                                           .blocking_async()
                                           .async_domain("test.quote.shared"));
                    a = u + 1u;
                };
            };
            $await {
                $async("second") {
                    UInt u = v * 3u;
                    $suspend("read_b", coro_stage("test.quote.second")
                                           .read_write("val", u)
                                           .blocking_async()
                                           .async_domain("test.quote.shared"));
                    b = u + 2u;
                };
            };
            out.write(x, a + b);
        };
        for (uint root_limit : {1u, 2u}) {
            auto stats = std::make_shared<AsyncOpStats>();
            WavefrontCoroSchedulerConfig cfg;
            cfg.thread_count = 48u;
            cfg.child_frame_capacity = 16u;
            cfg.execution_block_size = 32u;
            cfg.max_async_in_flight_batches = 2u;
            const CoroExtensionMemoryBinding handlers[]{
                {"test.quote.root", false, true, {}, root_limit},
                {"test.quote.first", false, true, {}, 2u},
                {"test.quote.second", false, true, {}, 2u}};
            const auto quote = WavefrontCoroScheduler<Buffer<uint>>::quote_device_memory(
                device, program, cfg, CoroExtensionMemoryBindings{handlers});
            WavefrontCoroScheduler wf{device, program, cfg};
            wf.register_extension_handler(
                stream, [&](WavefrontCoroExtensionPrepareContext &ctx,
                            const WavefrontCoroExtensionStage &stage)
                            -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                    if (!stage.extension) { return nullptr; }
                    const uint limit = stage.extension->schema() == "test.quote.root" ? root_limit : 2u;
                    return luisa::make_unique<DeferredFilteredAsyncAddHandler>(
                        "q-shared", 1u, false, ctx, stage, stats, limit);
                });
            const auto planned = wf.planned_device_memory_usage();
            wf.finalize();
            const auto live = wf.device_memory_usage();
            expect(planned == live);
            expect(quote == live);
            expect(live.dispatch_transient_peak_bytes ==
                   static_cast<uint64_t>(root_limit) * cfg.child_frame_capacity * sizeof(uint));
        }
    };

    "fused_submit_async_fallback_and_focus_slice_escape"_test = [&] {
        auto &device = dc.device;
        auto stream = device.create_stream();
        constexpr uint N = 32u;
        auto out_buf = device.create_buffer<uint>(N);

        // 1. Declined submit_async must fall back to synchronous dispatch_queue.
        {
            struct FusedFallbackHandler final : WavefrontCoroSchedulerExtensionHandler {
                Shader1D<ByteBuffer, Buffer<uint>, uint, uint> add_shader;
                uint fallback_calls{0u};
                FusedFallbackHandler(WavefrontCoroExtensionPrepareContext &ctx,
                                     const WavefrontCoroExtensionStage &stage) noexcept {
                    auto *desc = &ctx.frame_desc;
                    auto *val = &stage.binding("val");
                    auto fields = stage.dataflow->reconstruct_slots;
                    auto writes = stage.dataflow->required_def.slots;
                    Kernel1D k = [desc, val, fields, writes,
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
                            val->write<uint>(frame, val->read<uint>(frame) + 7u);
                            coro_frame_store(storage, slot, cap, frame, layout, soa,
                                             luisa::span{writes}, false, false);
                        };
                    };
                    add_shader = ctx.device.compile(k);
                }
                [[nodiscard]] luisa::string_view name() const noexcept override { return "fused-submit-fb"; }
                [[nodiscard]] WavefrontCoroExtensionExecution execution() const noexcept override {
                    return WavefrontCoroExtensionExecution::blocking_async;
                }
                [[nodiscard]] bool supports_command_list() const noexcept override { return true; }
                [[nodiscard]] bool submit_async(const WavefrontCoroExtensionDispatchContext &) noexcept override {
                    return false;
                }
                [[nodiscard]] BufferView<uint> dispatch_queue(const WavefrontCoroExtensionDispatchContext &ctx) noexcept override {
                    ++fallback_calls;
                    if (ctx.frame_count != 0u) {
                        auto cmd = add_shader(ctx.frame_buffer, ctx.frame_indices, ctx.frame_capacity, ctx.frame_count)
                                       .dispatch(ctx.frame_count);
                        if (ctx.command_list != nullptr) { (*ctx.command_list) << std::move(cmd); }
                        else { ctx.stream << std::move(cmd); }
                    }
                    return ctx.frame_indices;
                }
            };

            Coroutine<void(Buffer<uint>)> coro = [](BufferUInt out) {
                UInt tid = dispatch_x();
                UInt v = tid + 2u;
                $suspend("fb", coro_stage("luisa.test.fused.fallback").read_write("val", v).blocking_async());
                out.write(tid, v);
            };
            FusedCoroSchedulerConfig cfg;
            cfg.thread_count = 16u;
            cfg.execution_block_size = 32u;
            FusedCoroScheduler<Buffer<uint>> fused{device, coro, cfg};
            FusedFallbackHandler *h_ptr = nullptr;
            fused.register_extension_handler(
                stream, [&](WavefrontCoroExtensionPrepareContext &ctx,
                            const WavefrontCoroExtensionStage &stage)
                            -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                    if (!stage.extension || stage.extension->schema() != "luisa.test.fused.fallback") {
                        return nullptr;
                    }
                    auto h = luisa::make_unique<FusedFallbackHandler>(ctx, stage);
                    h_ptr = h.get();
                    return h;
                });
            luisa::vector<uint> got(N, 0u);
            stream << out_buf.copy_from(luisa::span{got}) << synchronize();
            stream << fused(out_buf).dispatch(N)
                   << out_buf.copy_to(luisa::span{got})
                   << synchronize();
            expect(h_ptr != nullptr && h_ptr->fallback_calls > 0u);
            for (uint i = 0u; i < N; ++i) { expect(got[i] == i + 9u); }
        }

        // 2. focus_slice_limit must decay past 1 to 0 so a handler requiring >= 2 frames makes progress.
        {
            struct PairReadyHandler final : WavefrontCoroSchedulerExtensionHandler {
                Shader1D<ByteBuffer, Buffer<uint>, uint, uint, uint> set_done_shader;
                uint calls{0u};
                uint slice_one_calls{0u};
                bool unlocked_after_slice_one{false};
                PairReadyHandler(WavefrontCoroExtensionPrepareContext &ctx,
                                 const WavefrontCoroExtensionStage &stage) noexcept {
                    auto *desc = &ctx.frame_desc;
                    auto *done_b = &stage.binding("done");
                    auto fields = stage.dataflow->reconstruct_slots;
                    auto writes = stage.dataflow->required_def.slots;
                    Kernel1D k = [desc, done_b, fields, writes,
                                  layout = ctx.frame_layout,
                                  soa = ctx.global_memory_soa](
                                     ByteBufferVar storage, BufferUInt indices,
                                     UInt cap, UInt count, UInt ready) noexcept {
                        auto i = dispatch_x();
                        $if (i < count) {
                            auto slot = indices.read(i);
                            auto frame = CoroFrame::create(desc);
                            coro_frame_load_into(frame, storage, slot, cap, layout, soa,
                                                 luisa::span{fields}, false, false);
                            done_b->write<uint>(frame, ready);
                            coro_frame_store(storage, slot, cap, frame, layout, soa,
                                             luisa::span{writes}, false, false);
                        };
                    };
                    set_done_shader = ctx.device.compile(k);
                }
                [[nodiscard]] luisa::string_view name() const noexcept override { return "fused-pair-ready"; }
                [[nodiscard]] bool supports_command_list() const noexcept override { return true; }
                [[nodiscard]] bool defer_while_other_queues_nonempty() const noexcept override { return true; }
                [[nodiscard]] BufferView<uint> dispatch_queue(const WavefrontCoroExtensionDispatchContext &ctx) noexcept override {
                    ++calls;
                    if (ctx.frame_count == 1u) {
                        ++slice_one_calls;
                    } else if (slice_one_calls > 0u) {
                        unlocked_after_slice_one = true;
                    }
                    // Complete once focus_slice_limit escapes back from 1 -> 0 (giving frame_count > 1),
                    // or fail-safe after 64 slice-1 calls so a regression fails the expect instead of hanging.
                    const uint ready = (unlocked_after_slice_one || slice_one_calls >= 64u) ? 1u : 0u;
                    if (ctx.frame_count != 0u) {
                        auto cmd = set_done_shader(ctx.frame_buffer, ctx.frame_indices,
                                                   ctx.frame_capacity, ctx.frame_count, ready)
                                       .dispatch(ctx.frame_count);
                        if (ctx.command_list != nullptr) { (*ctx.command_list) << std::move(cmd); }
                        else { ctx.stream << std::move(cmd); }
                    }
                    return ctx.frame_indices;
                }
            };

            Coroutine<void(Buffer<uint>)> coro = [](BufferUInt out) {
                UInt tid = dispatch_x();
                UInt v = tid * 3u + 1u;
                UInt done = 0u;
                $while (done == 0u) {
                    $suspend("pair", coro_stage("luisa.test.fused.pair_ready").read_write("done", done));
                };
                out.write(tid, v);
            };
            FusedCoroSchedulerConfig cfg;
            cfg.thread_count = 8u;
            cfg.execution_block_size = 32u;
            FusedCoroScheduler<Buffer<uint>> fused{device, coro, cfg};
            PairReadyHandler *p_ptr = nullptr;
            fused.register_extension_handler(
                stream, [&](WavefrontCoroExtensionPrepareContext &ctx,
                            const WavefrontCoroExtensionStage &stage)
                            -> luisa::unique_ptr<WavefrontCoroSchedulerExtensionHandler> {
                    if (!stage.extension || stage.extension->schema() != "luisa.test.fused.pair_ready") {
                        return nullptr;
                    }
                    auto h = luisa::make_unique<PairReadyHandler>(ctx, stage);
                    p_ptr = h.get();
                    return h;
                });
            luisa::vector<uint> got(8u, 0u);
            auto out8 = device.create_buffer<uint>(8u);
            stream << out8.copy_from(luisa::span{got}) << synchronize();
            stream << fused(out8).dispatch(8u)
                   << out8.copy_to(luisa::span{got})
                   << synchronize();
            expect(p_ptr != nullptr && p_ptr->slice_one_calls > 0u);
            expect(p_ptr != nullptr && p_ptr->slice_one_calls < 32u && p_ptr->unlocked_after_slice_one)
                << "focus_slice_limit must decay from 1 to 0 instead of livelocking at slice size 1";
            for (uint i = 0u; i < 8u; ++i) { expect(got[i] == i * 3u + 1u); }
        }
    };

    return luisa::test::coro_test::run_tests(argc, argv);
}
