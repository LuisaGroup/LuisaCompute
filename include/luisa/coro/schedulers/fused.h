//
// Single-responsibility FusedCoroScheduler:
//   - Zero active external extension handlers: compiles a single 3D
//     register-resident shader (reusing detail::run_register_spawn_jobs for
//     $spawn/$job) with zero global frame buffers and zero ring queues.
//   - One or more active external extension handlers: executes non-cut
//     continuations (and cut-free $spawn subtrees) inline in registers inside
//     a fused per-domain loop, spilling to packed SOA global storage and
//     ring queues ONLY when a lane hits an active external extension boundary
//     or a cut-bearing $spawn site.
//

#pragma once

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <utility>

#include <luisa/core/clock.h>
#include <luisa/core/dll_export.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/format.h>
#include <luisa/core/stl/functional.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/coro/coro_frame_storage.h>
#include <luisa/coro/coro_scheduler.h>
#include <luisa/coro/schedulers/detail/fused_plan.h>
#include <luisa/coro/schedulers/detail/register_spawn.h>
#include <luisa/coro/schedulers/wavefront_extension.h>
#include <luisa/dsl/coro_frame.h>
#include <luisa/dsl/coro_func.h>
#include <luisa/dsl/sugar.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/byte_buffer.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/shader.h>
#include <luisa/runtime/stream.h>

namespace luisa::compute::coro {

namespace detail {
LUISA_CORO_API void coro_scheduler_compile_shaders(
    luisa::span<luisa::move_only_function<void()>> jobs,
    uint max_threads);
}// namespace detail

struct FusedCoroSchedulerConfig {
    uint thread_count = 65536u;
    uint child_frame_capacity = 0u;
    uint3 block_size = luisa::make_uint3(128u, 1u, 1u);
    uint execution_block_size = 256u;
    bool global_memory_soa = true;
    uint frame_pack_min_jaccard_pct = 100u;
    uint max_async_in_flight_batches = 2u;
    uint shader_compile_threads = 1u;
    bool report_stats = false;
    ShaderOption shader_option{};
};

struct FusedCoroDispatchStats {
    bool collected{false};
    bool used_zero_cut_kernel{false};
    uint64_t iteration_count{0u};
    uint64_t entry_dispatched{0u};
    uint64_t cut_spills{0u};
    uint64_t resumed_count{0u};
    uint64_t extension_count{0u};
    double elapsed_ms{0.0};
};

template<typename... Args>
class FusedCoroScheduler : public CoroScheduler<Args...> {

public:
    using Coro = Coroutine<void(Args...)>;
    using Config = FusedCoroSchedulerConfig;
    using ExtensionHandler = WavefrontCoroSchedulerExtensionHandler;

private:
    struct RegisteredExtStage {
        WavefrontCoroExtensionStage stage;
        luisa::unique_ptr<ExtensionHandler> handler;
        uint32_t domain_id{0u};
        uint32_t depth{0u};
        uint32_t queue_id{detail::kFusedInvalidQueue};
        uint32_t next_queue_id{detail::kFusedInvalidQueue};
        WavefrontCoroExtensionExecution execution{WavefrontCoroExtensionExecution::stage};
        bool is_blocking_async{false};
        bool is_self_loop{false};
        size_t async_domain_index{0u};
        luisa::vector<size_t> before_resume_chain;
    };

    struct RegisterSpawnGraphView {
        const detail::FusedCoroPlan *plan{nullptr};
        const luisa::vector<typename Coro::Subroutine> *subroutines{nullptr};

        struct GraphProxy {
            const detail::FusedCoroPlan *p{nullptr};
            [[nodiscard]] size_t node_count() const noexcept { return p->nodes.size(); }
            [[nodiscard]] const CoroGraph::Node &node(size_t i) const noexcept { return p->nodes[i]; }
            [[nodiscard]] const CoroGraph::FrameDomain &frame_domain(size_t d) const noexcept {
                return p->frame_domains[d];
            }
            [[nodiscard]] size_t spawn_edge_count() const noexcept { return p->spawn_edges.size(); }
            [[nodiscard]] const CoroGraph::SpawnEdge &spawn_edge(size_t i) const noexcept {
                return p->spawn_edges[i];
            }
            [[nodiscard]] luisa::span<const CoroGraph::SpawnEdge> spawn_edges() const noexcept {
                return p->spawn_edges;
            }
            [[nodiscard]] luisa::span<const CoroGraph::JoinEdge> join_edges() const noexcept {
                return p->join_edges;
            }
        };

        [[nodiscard]] GraphProxy graph() const noexcept { return GraphProxy{plan}; }
        [[nodiscard]] const typename Coro::Subroutine &operator[](size_t i) const noexcept {
            return (*subroutines)[i];
        }
    };

    Config _config;
    Device *_device{nullptr};
    detail::FusedCoroPlan _plan;
    luisa::vector<typename Coro::Subroutine> _subroutines;
    luisa::vector<uint32_t> _trigger_tokens;
    luisa::vector<CoroGraph::Boundary> _boundaries;
    luisa::vector<RegisteredExtStage> _ext_stages;
    luisa::vector<luisa::string> _async_domain_names;
    luisa::vector<uint> _domain_max_async_slots;
    uint _global_async_max_slots{0u};
    luisa::vector<uint32_t> _boundary_entry_queue;
    luisa::vector<uint8_t> _domain_active;
    luisa::vector<uint8_t> _site_needs_cut;

    bool _finalized{false};
    bool _uses_cut_runtime{false};
    bool _has_dispatched{false};
    uint64_t _next_async_generation{0ull};
    luisa::vector<uint64_t> _shader_structure_hashes;
    size_t _shared_spill_tail_group_count{0u};
    size_t _shared_spill_tail_edge_count{0u};
    size_t _shared_spill_tail_saved_edges{0u};
    FusedCoroDispatchStats _last_dispatch_stats;

    [[nodiscard]] static uint _effective_async_max_slots(
        const Config &cfg, bool has_extensions) noexcept {
        if (!has_extensions) { return 0u; }
        uint slots = std::clamp<uint>(
            std::max<uint>(1u, cfg.max_async_in_flight_batches), 1u, 8u);
        if (const auto *raw_slots = std::getenv("LUISA_CORO_ASYNC_MAX_SLOTS")) {
            char *end = nullptr;
            const auto parsed = std::strtoul(raw_slots, &end, 10);
            if (end != raw_slots && *end == '\0' && parsed >= 1ul && parsed <= 8ul) {
                slots = static_cast<uint>(parsed);
            }
        }
        return slots;
    }

    // Zero-cut single register-resident kernel (compiled only when 0 active cuts).
    Shader3D<Args...> _zero_cut_shader;

    // Cut-capable fused runtime resources (allocated only when >= 1 active cuts).
    luisa::vector<ByteBuffer> _frame_buffers;
    Buffer<uint> _ring_slots;
    Buffer<uint> _tails;
    Buffer<uint> _join_counters;
    Buffer<uint> _ext_scratch_indices;
    Buffer<uint> _admit_child_heads;
    uint64_t _continuation_dispatch_seq{0ull};
    uint64_t _async_consumer_dispatch_seq{0ull};
    Buffer<uint> _advance_ready_flags;

    Shader1D<Buffer<uint>, Buffer<uint>, uint> _init_shader;
    Shader1D<Buffer<uint>, Buffer<uint>, uint4> _unwrap_ring_shader;
    Shader1D<Buffer<uint>, Buffer<uint>, Buffer<uint>, uint4> _enqueue_contiguous_shader;
    Shader1D<Buffer<uint>, Buffer<uint>, Buffer<uint>, Buffer<uint>, uint4, uint4> _enqueue_filtered_shader;
    Shader1D<Buffer<uint>, Buffer<uint>, Buffer<uint>, uint4, uint4, Args...> _domain0_shader;
    luisa::vector<Shader1D<Buffer<uint>, Buffer<uint>, Buffer<uint>, uint4, Args...>> _resume_shaders;
    luisa::vector<Shader1D<Buffer<uint>, Buffer<uint>, Buffer<uint>, Buffer<uint>, uint, uint>> _admit_shaders;

    [[nodiscard]] static auto _dispatch_id_from_linear_index(UInt global_index, UInt3 shape) noexcept {
        auto index_z = global_index / (shape.x * shape.y);
        auto index_xy = global_index - index_z * shape.x * shape.y;
        auto index_y = index_xy / shape.x;
        auto index_x = index_xy - index_y * shape.x;
        return make_uint3(index_x, index_y, index_z);
    }

    [[nodiscard]] static const Expression *_read_physical_field_expr(
        const Expr<ByteBuffer> &buffer,
        const Expr<uint> &frame_index,
        const Expr<uint> &capacity,
        const CoroFrameDesc &desc,
        const CoroFrameStorageLayout &layout,
        bool soa,
        size_t field_index) noexcept {
        auto *fb = luisa::compute::detail::FunctionBuilder::current();
        const Type *type = desc.frame_field_type(field_index);
        UInt offset = def(0u);
        if (soa) {
            LUISA_ASSERT(layout.field_strides[field_index] != 0u,
                         "FusedCoroScheduler reading unallocated field {}.", field_index);
            offset = coro_frame_runtime_soa_offset(frame_index, capacity, layout, field_index);
        } else {
            offset = static_cast<uint>(layout.field_offsets[field_index]) +
                     frame_index * static_cast<uint>(layout.frame_stride);
        }
        coro_frame_mark_raw_access(layout);
        return fb->call(
            type, CallOp::BYTE_BUFFER_READ,
            {buffer.expression(), luisa::compute::detail::extract_expression(offset)});
    }

    static void _write_physical_field_expr(
        const Expr<ByteBuffer> &buffer,
        const Expr<uint> &frame_index,
        const Expr<uint> &capacity,
        const CoroFrameStorageLayout &layout,
        bool soa,
        size_t field_index,
        const Expression *value_expr) noexcept {
        auto *fb = luisa::compute::detail::FunctionBuilder::current();
        UInt offset = def(0u);
        if (soa) {
            LUISA_ASSERT(layout.field_strides[field_index] != 0u,
                         "FusedCoroScheduler writing unallocated field {}.", field_index);
            offset = coro_frame_runtime_soa_offset(frame_index, capacity, layout, field_index);
        } else {
            offset = static_cast<uint>(layout.field_offsets[field_index]) +
                     frame_index * static_cast<uint>(layout.frame_stride);
        }
        coro_frame_mark_raw_access(layout);
        fb->call(
            CallOp::BYTE_BUFFER_WRITE,
            {buffer.expression(), luisa::compute::detail::extract_expression(offset), value_expr});
    }

    static void _emit_enqueue(
        const Expr<Buffer<uint>> &rings,
        const Expr<Buffer<uint>> &tails,
        const detail::FusedQueueInfo &q,
        const Expr<uint> &slot) noexcept {
        auto pos = tails.atomic(q.tail_index).fetch_add(1u);
        rings.write(q.ring_base + (pos % q.ring_cap), slot);
    }

    [[nodiscard]] UInt _resolve_ancestor_slot(
        luisa::span<const size_t> hop_domains,
        const UInt &base_slot,
        const luisa::unordered_map<size_t, Expr<ByteBuffer>> &buf_exprs,
        luisa::unordered_map<size_t, UInt> &cached_slots) const noexcept {
        UInt cur = def(base_slot);
        for (size_t hd : hop_domains) {
            const size_t target_anc = _plan.domains[hd].parent_domain_id;
            auto [it, inserted] = cached_slots.try_emplace(target_anc, def(0u));
            if (inserted) {
                const auto &hd_dom = _plan.domains[hd];
                const size_t ps_field = *hd_dom.parent_slot_field;
                auto *expr = _read_physical_field_expr(
                    buf_exprs.at(hd), cur, hd_dom.capacity, hd_dom.frame_desc,
                    hd_dom.layout, _config.global_memory_soa, ps_field);
                it->second = Expr<uint>{expr};
            }
            cur = it->second;
        }
        return cur;
    }

    void _compile_zero_cut_shader() noexcept {
        _uses_cut_runtime = false;
        RegisterSpawnGraphView view{&_plan, &_subroutines};
        const auto &root_desc = _plan.domains[0].frame_desc;
        Kernel3D kernel = [this, view, root_desc](Var<Args>... args) noexcept {
            set_block_size(_config.block_size);
            auto frame = CoroFrame::create(&root_desc);
            auto id = dispatch_id();
            auto sz = dispatch_size();
            frame.coro_id = id;
            frame.dispatch_size_x = sz.x;
            frame.dispatch_size_y = sz.y;
            frame.dispatch_size_z = sz.z;
            frame.target_token = 0u;
            _subroutines[0u](frame, args...);
            if (!_plan.has_spawn) {
                $while (!frame.is_terminated()) {
                    auto dispatch = switch_(frame.target_token);
                    for (size_t i = 1u; i < _subroutines.size(); ++i) {
                        if (!_subroutines[i]) { continue; }
                        dispatch = std::move(dispatch).case_(
                            _trigger_tokens[i], [&, i] {
                                _subroutines[i](frame, args...);
                            });
                    }
                    std::move(dispatch).default_([] {});
                };
            } else {
                $while (!frame.is_terminated()) {
                    auto dispatch = switch_(frame.target_token);
                    for (size_t i = 1u; i < _plan.nodes.size(); ++i) {
                        const auto &n = _plan.nodes[i];
                        if (n.domain_id != 0u ||
                            n.role != CoroGraph::Node::Role::continuation ||
                            !_subroutines[i]) {
                            continue;
                        }
                        const size_t matched_se = [&]() noexcept -> size_t {
                            for (size_t se_i = 0u; se_i < _plan.spawn_edges.size(); ++se_i) {
                                const auto &se = _plan.spawn_edges[se_i];
                                if (se.parent_domain_id == 0u &&
                                    se.after_spawn_node_index == n.index) {
                                    return se_i;
                                }
                            }
                            return _plan.spawn_edges.size();
                        }();
                        dispatch = std::move(dispatch).case_(
                            static_cast<uint>(n.token), [&, i, matched_se] {
                                if (matched_se < _plan.spawn_edges.size()) {
                                    detail::run_register_spawn_jobs<RegisterSpawnGraphView, Args...>(
                                        view, matched_se, frame, args...);
                                }
                                _subroutines[i](frame, args...);
                            });
                    }
                    std::move(dispatch).default_([] {});
                };
            }
        };
        if (kernel.function()->name().empty()) {
            kernel.function()->set_name("fused_register_megakernel");
        }
        _shader_structure_hashes.emplace_back(kernel.function()->function().hash());
        _zero_cut_shader = detail::coro_scheduler_label_shader(
            _device->compile(
                kernel,
                detail::coro_scheduler_shader_option(
                    _config.shader_option, "fused_register_megakernel")),
            "fused_register_megakernel");
        _subroutines.clear();
        _finalized = true;
    }

    void _compile_cut_runtime() noexcept {
        _uses_cut_runtime = true;
        const size_t G = _plan.domains.size();
        const size_t total_nodes = _plan.nodes.size();
        const bool soa = _config.global_memory_soa;
        RegisterSpawnGraphView view{&_plan, &_subroutines};

        // 1. Allocate buffers directly from the shared buffer specification so
        //    pre-allocation quotes and real device allocations cannot drift.
        bool any_filtered = false;
        luisa::vector<detail::CoroAsyncTransientStageInfo> async_stages;
        for (const auto &reg : _ext_stages) {
            if (reg.handler != nullptr &&
                reg.execution != WavefrontCoroExtensionExecution::before_resume &&
                reg.handler->supports_filtered_advance()) {
                any_filtered = true;
            }
            if (reg.handler != nullptr && reg.is_blocking_async &&
                reg.domain_id < _plan.domains.size()) {
                async_stages.push_back(detail::CoroAsyncTransientStageInfo{
                    .frame_domain_id = reg.domain_id,
                    .domain_buffer_bytes =
                        static_cast<uint64_t>(_plan.domains[reg.domain_id].capacity) *
                        sizeof(uint),
                    .async_domain_index = reg.async_domain_index});
            }
        }
        const auto buf_spec = detail::build_fused_coro_buffer_spec(
            _plan, _domain_active, true, any_filtered,
            async_stages, _domain_max_async_slots, _global_async_max_slots);
        _frame_buffers.resize(G);
        for (size_t d = 0u; d < G; ++d) {
            if (buf_spec.frame_buffer_bytes[d] == 0u) { continue; }
            _frame_buffers[d] = _device->create_byte_buffer(buf_spec.frame_buffer_bytes[d]);
        }
        _ring_slots = _device->create_buffer<uint>(buf_spec.ring_slots_count);
        _tails = _device->create_buffer<uint>(buf_spec.tails_count);
        _join_counters = _device->create_buffer<uint>(buf_spec.join_counters_count);
        _ext_scratch_indices = _device->create_buffer<uint>(buf_spec.ext_scratch_indices_count);
        _admit_child_heads = _device->create_buffer<uint>(buf_spec.admit_child_heads_count);
        if (buf_spec.advance_ready_flags_count != 0u) {
            _advance_ready_flags =
                _device->create_buffer<uint>(buf_spec.advance_ready_flags_count);
        }

        luisa::vector<luisa::move_only_function<void()>> pending_compilations;
        auto enqueue_compile = [&]<typename ShaderT, typename KernelT>(
                                   ShaderT &slot, KernelT &&kernel,
                                   ShaderOption option, luisa::string stage) {
            if (kernel.function()->name().empty()) {
                kernel.function()->set_name(stage);
            }
            const auto h = kernel.function()->function().hash();
            _shader_structure_hashes.emplace_back(h);
            if (_config.shader_compile_threads <= 1u) {
                slot = detail::coro_scheduler_label_shader(
                    _device->compile(kernel, std::move(option)), stage);
            } else {
                pending_compilations.emplace_back(
                    [dev = _device, &slot,
                     kernel = std::forward<KernelT>(kernel),
                     option = std::move(option),
                     stage = std::move(stage)]() mutable {
                        slot = detail::coro_scheduler_label_shader(
                            dev->compile(kernel, std::move(option)), stage);
                    });
            }
        };

        // 2. Utility shaders.
        {
            const auto &d0_fq = _plan.queues[_plan.domains[0].free_queue_id];
            luisa::vector<uint32_t> child_free_bases;
            luisa::vector<uint32_t> child_free_caps;
            for (size_t d = 1u; d < G; ++d) {
                if (!_domain_active[d]) { continue; }
                const auto &fq = _plan.queues[_plan.domains[d].free_queue_id];
                child_free_bases.emplace_back(fq.ring_base);
                child_free_caps.emplace_back(fq.capacity);
            }
            Kernel1D init_k = [d0_base = d0_fq.ring_base,
                               child_free_bases = std::move(child_free_bases),
                               child_free_caps = std::move(child_free_caps),
                               total_jc = _plan.total_join_counter_slots](
                                  BufferUInt rings, BufferUInt join_counters,
                                  UInt active_cap0) noexcept {
                auto x = dispatch_x();
                $if (x < active_cap0) {
                    rings.write(d0_base + x, x);
                };
                $if (x < total_jc) {
                    join_counters.write(x, 0u);
                };
                for (size_t i = 0u; i < child_free_bases.size(); ++i) {
                    $if (x < child_free_caps[i]) {
                        rings.write(child_free_bases[i] + x, x);
                    };
                }
            };
            enqueue_compile(
                _init_shader, std::move(init_k),
                detail::coro_scheduler_shader_option(_config.shader_option, "fused_init"),
                "fused_init");

            Kernel1D unwrap_k = [](BufferUInt rings, BufferUInt dst, UInt4 src_desc) noexcept {
                auto x = dispatch_x();
                $if (x >= src_desc.w) { $return(); };
                auto rcap = compute::max(src_desc.y, 1u);
                auto slot = rings.read(src_desc.x + ((src_desc.z + x) % rcap));
                dst.write(x, slot);
            };
            enqueue_compile(
                _unwrap_ring_shader, std::move(unwrap_k),
                detail::coro_scheduler_shader_option(_config.shader_option, "fused_unwrap_ring"),
                "fused_unwrap_ring");

            Kernel1D enq_k = [](BufferUInt src, BufferUInt rings, BufferUInt tails,
                                UInt4 dst_desc) noexcept {
                auto x = dispatch_x();
                $if (x >= dst_desc.w) { $return(); };
                auto slot = src.read(x);
                auto pos = tails.atomic(dst_desc.z).fetch_add(1u);
                rings.write(dst_desc.x + (pos % compute::max(dst_desc.y, 1u)), slot);
            };
            enqueue_compile(
                _enqueue_contiguous_shader, std::move(enq_k),
                detail::coro_scheduler_shader_option(_config.shader_option, "fused_enqueue"),
                "fused_enqueue");

            if (any_filtered) {
                Kernel1D enq_filt_k = [](BufferUInt src, BufferUInt flags,
                                         BufferUInt rings, BufferUInt tails,
                                         UInt4 ready_desc, UInt4 unready_desc) noexcept {
                    auto x = dispatch_x();
                    $if (x >= ready_desc.w) { $return(); };
                    auto slot = src.read(x);
                    auto ready = flags.read(x) != 0u;
                    $if (ready) {
                        auto pos = tails.atomic(ready_desc.z).fetch_add(1u);
                        rings.write(ready_desc.x + (pos % compute::max(ready_desc.y, 1u)), slot);
                    } $else {
                        auto pos = tails.atomic(unready_desc.z).fetch_add(1u);
                        rings.write(unready_desc.x + (pos % compute::max(unready_desc.y, 1u)), slot);
                    };
                };
                enqueue_compile(
                    _enqueue_filtered_shader, std::move(enq_filt_k),
                    detail::coro_scheduler_shader_option(
                        _config.shader_option, "fused_enqueue_filtered"),
                    "fused_enqueue_filtered");
            }
        }

        // Precompute per-node active extension cuts (from_ni -> list of (token, to_ni, ext_q, spill_fields)).
        struct CutEdge {
            uint32_t raw_token{0u};
            uint32_t resume_token{0u};
            uint32_t queue_id{detail::kFusedInvalidQueue};
            luisa::vector<size_t> spill_fields;
        };
        luisa::vector<luisa::vector<CutEdge>> node_ext_cuts(total_nodes);
        luisa::vector<luisa::vector<size_t>> domain_cut_entry_nodes(G);
        auto append_unique_node = [](luisa::vector<size_t> &v, size_t n) {
            if (std::find(v.begin(), v.end(), n) == v.end()) { v.emplace_back(n); }
        };
        for (size_t bi = 0u; bi < _boundaries.size(); ++bi) {
            const uint32_t eq = _boundary_entry_queue[bi];
            if (eq == detail::kFusedInvalidQueue) { continue; }
            const auto &b = _boundaries[bi];
            const size_t d = _plan.boundary_domains[bi];
            luisa::vector<size_t> extra;
            extra.emplace_back(6u);
            for (size_t f : b.source_store.slots) { extra.emplace_back(f); }
            for (size_t f : b.target_live.slots) { extra.emplace_back(f); }
            for (const auto &st : b.stages) {
                for (size_t f : st.reconstruct_slots) { extra.emplace_back(f); }
                for (size_t f : st.def.slots) { extra.emplace_back(f); }
                for (size_t f : st.required_def.slots) { extra.emplace_back(f); }
            }
            for (const auto &bind : b.bindings) {
                for (size_t f : bind.reconstruct_slots()) { extra.emplace_back(f); }
            }
            auto spill = detail::fused_plan_live_fields_for_node(
                _plan, d, b.to_index, soa, extra);
            std::sort(spill.begin(), spill.end());
            node_ext_cuts[b.from_index].emplace_back(CutEdge{
                .raw_token = static_cast<uint32_t>(b.token),
                .resume_token = _trigger_tokens[b.to_index],
                .queue_id = eq,
                .spill_fields = std::move(spill)});
            append_unique_node(domain_cut_entry_nodes[d], b.to_index);
        }

        // Factor identical per-domain extension cut tails out of individual
        // continuation switch cases into one shared post-step switch per domain.
        // All active cuts in domain `d` that target the same `raw_token` with the
        // exact same `(resume_token, spill_fields)` share ONE post-step frame-store
        // tail. When multiple sources use different extension queues (handlers),
        // each source case writes only a compact `(ring_base, ring_cap, tail_index)`
        // route register + `spill_route_valid` flag while the shared tail performs
        // the single `coro_frame_store` and enqueues into that source's own queue.
        struct SharedCutGroup {
            uint32_t raw_token{0u};
            uint32_t resume_token{0u};
            uint32_t queue_id{detail::kFusedInvalidQueue};
            bool uniform_queue{true};
            size_t source_edge_count{0u};
            luisa::vector<size_t> spill_fields;
        };
        struct RoutedCutEdge {
            uint32_t raw_token{0u};
            uint32_t queue_id{detail::kFusedInvalidQueue};
        };
        luisa::vector<luisa::vector<SharedCutGroup>> shared_ext_cuts(G);
        luisa::vector<luisa::vector<RoutedCutEdge>> node_routed_cuts(total_nodes);
        _shared_spill_tail_group_count = 0u;
        _shared_spill_tail_edge_count = 0u;
        _shared_spill_tail_saved_edges = 0u;

        for (size_t d = 0u; d < G; ++d) {
            if (!_domain_active[d]) { continue; }
            luisa::unordered_set<uint32_t> control_blocked;
            luisa::unordered_set<uint32_t> noncut_blocked;
            luisa::unordered_set<uint32_t> contract_blocked;
            for (size_t bi = 0u; bi < _boundaries.size(); ++bi) {
                if (_plan.boundary_domains[bi] == d &&
                    _boundary_entry_queue[bi] == detail::kFusedInvalidQueue) {
                    noncut_blocked.emplace(static_cast<uint32_t>(_boundaries[bi].token));
                }
            }
            for (size_t se_i = 0u; se_i < _plan.spawn_sites.size(); ++se_i) {
                if (!_site_needs_cut[se_i]) { continue; }
                const auto &site = _plan.spawn_sites[se_i];
                if (site.parent_domain_id == d) {
                    control_blocked.emplace(site.spawn_token);
                    if (site.has_stolen_job && site.is_joined) {
                        control_blocked.emplace(site.join_token);
                    }
                }
            }
            if (d > 0u && _plan.domains[d].owner_join_edge_idx < _plan.join_edges.size()) {
                control_blocked.emplace(
                    static_cast<uint32_t>(
                        _plan.join_edges[_plan.domains[d].owner_join_edge_idx].child_exit_token));
            }
            luisa::unordered_map<uint32_t, const CutEdge *> canonical;
            luisa::unordered_map<uint32_t, size_t> edge_counts;
            luisa::unordered_map<uint32_t, bool> uniform_queue;
            luisa::vector<uint32_t> token_order;
            for (size_t ni = 0u; ni < total_nodes; ++ni) {
                if (_plan.nodes[ni].domain_id != d) { continue; }
                luisa::unordered_set<uint32_t> seen_in_node;
                for (const auto &ce : node_ext_cuts[ni]) {
                    if (!seen_in_node.emplace(ce.raw_token).second) {
                        contract_blocked.emplace(ce.raw_token);
                    }
                    auto [it, inserted] = canonical.emplace(ce.raw_token, &ce);
                    if (inserted) {
                        token_order.emplace_back(ce.raw_token);
                        uniform_queue.emplace(ce.raw_token, true);
                    } else {
                        if (it->second->resume_token != ce.resume_token ||
                            it->second->spill_fields != ce.spill_fields) {
                            contract_blocked.emplace(ce.raw_token);
                        }
                        if (it->second->queue_id != ce.queue_id) {
                            uniform_queue[ce.raw_token] = false;
                        }
                    }
                    ++edge_counts[ce.raw_token];
                }
            }
            for (size_t ni = 0u; ni < total_nodes; ++ni) {
                if (_plan.nodes[ni].domain_id != d) { continue; }
                for (size_t to_ni : _plan.nodes[ni].targets) {
                    const uint32_t tok = _trigger_tokens[to_ni];
                    if (!canonical.contains(tok)) { continue; }
                    const bool has_cut = std::any_of(
                        node_ext_cuts[ni].begin(), node_ext_cuts[ni].end(),
                        [tok](const CutEdge &ce) noexcept { return ce.raw_token == tok; });
                    if (!has_cut) { noncut_blocked.emplace(tok); }
                }
            }
            luisa::unordered_set<uint32_t> hoisted_uniform;
            luisa::unordered_set<uint32_t> hoisted_routed;
            for (uint32_t tok : token_order) {
                if (control_blocked.contains(tok) || contract_blocked.contains(tok)) { continue; }
                const size_t cnt = edge_counts[tok];
                if (cnt == 0u) { continue; }
                const bool is_uniform = uniform_queue[tok] && !noncut_blocked.contains(tok);
                if (!is_uniform && cnt < 2u) { continue; }
                const CutEdge *canon = canonical[tok];
                shared_ext_cuts[d].emplace_back(SharedCutGroup{
                    .raw_token = tok,
                    .resume_token = canon->resume_token,
                    .queue_id = is_uniform ? canon->queue_id : detail::kFusedInvalidQueue,
                    .uniform_queue = is_uniform,
                    .source_edge_count = cnt,
                    .spill_fields = canon->spill_fields});
                if (is_uniform) {
                    hoisted_uniform.emplace(tok);
                } else {
                    hoisted_routed.emplace(tok);
                }
                if (cnt >= 2u) {
                    ++_shared_spill_tail_group_count;
                    _shared_spill_tail_edge_count += cnt;
                    _shared_spill_tail_saved_edges += (cnt - 1u);
                }
            }
            if (!hoisted_uniform.empty() || !hoisted_routed.empty()) {
                for (size_t ni = 0u; ni < total_nodes; ++ni) {
                    if (_plan.nodes[ni].domain_id != d || node_ext_cuts[ni].empty()) { continue; }
                    auto &cuts = node_ext_cuts[ni];
                    for (const auto &ce : cuts) {
                        if (hoisted_routed.contains(ce.raw_token)) {
                            node_routed_cuts[ni].emplace_back(RoutedCutEdge{
                                .raw_token = ce.raw_token,
                                .queue_id = ce.queue_id});
                        }
                    }
                    cuts.erase(
                        std::remove_if(cuts.begin(), cuts.end(),
                                       [&](const CutEdge &ce) noexcept {
                                           return hoisted_uniform.contains(ce.raw_token) ||
                                                  hoisted_routed.contains(ce.raw_token);
                                       }),
                        cuts.end());
                }
            }
        }

        // Precompute per-spawn-site spill fields & domain cut-entry nodes for cut-bearing spawns.
        for (size_t se_i = 0u; se_i < _plan.spawn_sites.size(); ++se_i) {
            if (!_site_needs_cut[se_i]) { continue; }
            const auto &site = _plan.spawn_sites[se_i];
            const auto &se = _plan.spawn_edges[se_i];
            const size_t pd = site.parent_domain_id;
            if (site.has_stolen_job) {
                append_unique_node(domain_cut_entry_nodes[pd], *site.stolen_entry_node_index);
            }
            append_unique_node(domain_cut_entry_nodes[pd], site.after_spawn_node_index);
            for (const auto &jg : se.jobs) {
                append_unique_node(domain_cut_entry_nodes[jg.child_domain_id], jg.child_entry_node_index);
            }
        }

        // 3. Per-cut-bearing SpawnEdge admit shaders.
        _admit_shaders.resize(_plan.spawn_sites.size());
        for (size_t se_i = 0u; se_i < _plan.spawn_sites.size(); ++se_i) {
            if (!_site_needs_cut[se_i]) { continue; }
            const auto &se = _plan.spawn_edges[se_i];
            const auto &site = _plan.spawn_sites[se_i];
            const size_t pd = site.parent_domain_id;
            const auto &sp_q = _plan.queues[site.spawner_queue_id];

            luisa::unordered_map<size_t, ByteBuffer *> needed_bufs;
            needed_bufs.emplace(pd, &_frame_buffers[pd]);
            luisa::vector<luisa::vector<detail::FusedResolvedField>> r_seeds(se.jobs.size());
            luisa::vector<luisa::vector<std::pair<size_t, detail::FusedResolvedField>>> r_shared(se.jobs.size());
            for (size_t j = 0u; j < se.jobs.size(); ++j) {
                const auto &jg = se.jobs[j];
                const size_t cd = jg.child_domain_id;
                needed_bufs.emplace(cd, &_frame_buffers[cd]);
                for (const auto &m : jg.seed_mappings) {
                    auto rf = detail::fused_plan_resolve_field(_plan, pd, m.parent_field_index, soa);
                    needed_bufs.emplace(rf.domain_id, &_frame_buffers[rf.domain_id]);
                    for (size_t hd : rf.hop_domains) {
                        needed_bufs.emplace(hd, &_frame_buffers[hd]);
                        needed_bufs.emplace(_plan.domains[hd].parent_domain_id,
                                            &_frame_buffers[_plan.domains[hd].parent_domain_id]);
                    }
                    r_seeds[j].emplace_back(std::move(rf));
                }
                for (const auto &m : jg.shared_read_mappings) {
                    if (!detail::fused_plan_is_field_omitted(_plan, cd, m.child_field_index, soa)) {
                        auto rf = detail::fused_plan_resolve_field(_plan, pd, m.parent_field_index, soa);
                        needed_bufs.emplace(rf.domain_id, &_frame_buffers[rf.domain_id]);
                        for (size_t hd : rf.hop_domains) {
                            needed_bufs.emplace(hd, &_frame_buffers[hd]);
                            needed_bufs.emplace(_plan.domains[hd].parent_domain_id,
                                                &_frame_buffers[_plan.domains[hd].parent_domain_id]);
                        }
                        r_shared[j].emplace_back(m.child_field_index, std::move(rf));
                    }
                }
            }

            Kernel1D admit_k =
                [this, se_i, pd, sp_q, soa,
                 needed_bufs = std::move(needed_bufs),
                 r_seeds = std::move(r_seeds),
                 r_shared = std::move(r_shared)](
                    BufferUInt rings, BufferUInt tails,
                    BufferUInt join_counters, BufferUInt child_heads,
                    UInt spawner_head, UInt count) noexcept {
                    auto x = dispatch_x();
                    $if (x >= count) { $return(); };
                    const auto &se_ref = _plan.spawn_edges[se_i];
                    const auto &site_ref = _plan.spawn_sites[se_i];
                    const auto &pdom = _plan.domains[pd];
                    luisa::unordered_map<size_t, Expr<ByteBuffer>> buf_exprs;
                    for (auto [di, bptr] : needed_bufs) {
                        buf_exprs.emplace(di, Expr<ByteBuffer>{*bptr});
                    }
                    auto parent_slot = rings.read(sp_q.ring_base + ((spawner_head + x) % sp_q.ring_cap));
                    if (site_ref.needs_join_counter) {
                        join_counters.write(site_ref.join_counter_offset + parent_slot,
                                            site_ref.initial_join_count);
                    }
                    const auto &pbuf = buf_exprs.at(pd);
                    luisa::unordered_map<size_t, UInt> cached_anc;
                    auto copy_resolved = [&](size_t target_cd, const UInt &child_slot,
                                             size_t child_field_idx,
                                             const detail::FusedResolvedField &rf) {
                        const auto &cdom = _plan.domains[target_cd];
                        const auto &anc_dom = _plan.domains[rf.domain_id];
                        UInt src_slot = rf.hop_domains.empty() ?
                                            parent_slot :
                                            _resolve_ancestor_slot(
                                                rf.hop_domains, parent_slot, buf_exprs, cached_anc);
                        auto *val = _read_physical_field_expr(
                            buf_exprs.at(rf.domain_id), src_slot, anc_dom.capacity,
                            anc_dom.frame_desc, anc_dom.layout, soa, rf.field_index);
                        _write_physical_field_expr(
                            buf_exprs.at(target_cd), child_slot, cdom.capacity,
                            cdom.layout, soa, child_field_idx, val);
                    };

                    for (size_t j = 0u; j < se_ref.jobs.size(); ++j) {
                        const auto &jg = se_ref.jobs[j];
                        const size_t cd = jg.child_domain_id;
                        const auto &cdom = _plan.domains[cd];
                        const auto &cbuf = buf_exprs.at(cd);
                        const auto &cfq = _plan.queues[cdom.free_queue_id];
                        auto chead = child_heads.read(static_cast<uint>(j));
                        auto child_slot = rings.read(cfq.ring_base + ((chead + x) % cfq.ring_cap));

                        for (size_t r = 0u; r < CoroFrameDesc::reserved_field_count - 1u; ++r) {
                            if (cdom.needed_reserved[r]) {
                                auto *rval = _read_physical_field_expr(
                                    pbuf, parent_slot, pdom.capacity, pdom.frame_desc,
                                    pdom.layout, soa, r);
                                _write_physical_field_expr(
                                    cbuf, child_slot, cdom.capacity, cdom.layout, soa, r, rval);
                            }
                        }
                        if (jg.is_joined) {
                            _write_physical_field_expr(
                                cbuf, child_slot, cdom.capacity, cdom.layout,
                                soa, *cdom.parent_slot_field,
                                luisa::compute::detail::extract_expression(parent_slot));
                        }
                        for (size_t mi = 0u; mi < jg.seed_mappings.size(); ++mi) {
                            copy_resolved(cd, child_slot, jg.seed_mappings[mi].child_field_index,
                                          r_seeds[j][mi]);
                        }
                        for (const auto &[cf, rf] : r_shared[j]) {
                            copy_resolved(cd, child_slot, cf, rf);
                        }
                        coro_frame_write_field(
                            cbuf, child_slot, cdom.capacity, cdom.layout, soa, 6u,
                            _trigger_tokens[jg.child_entry_node_index]);
                        _emit_enqueue(rings, tails, _plan.queues[cdom.resume_queue_id], child_slot);
                    }
                    if (site_ref.has_stolen_job || !site_ref.is_joined) {
                        _emit_enqueue(rings, tails, _plan.queues[pdom.resume_queue_id], parent_slot);
                    }
                };
            enqueue_compile(
                _admit_shaders[se_i], std::move(admit_k),
                detail::coro_scheduler_shader_option(
                    _config.shader_option, luisa::format("fused_admit_{}", se_i)),
                luisa::format("fused_admit_{}", se_i));
        }

        // Helper emitting the in-register continuation loop for domain `d`,
        // shared between `_domain0_shader` (domain 0, unified entry + resume with
        // on-demand slot alloc) and `_resume_shaders[d]` (child domains 1..G-1,
        // pre-owned slot).
        auto emit_domain_body =
            [this, &node_ext_cuts, &node_routed_cuts, &shared_ext_cuts, view, soa](
                size_t d,
                CoroFrame &frame,
                UInt &slot,
                Bool &has_slot,
                Bool &spilled,
                const Expr<Buffer<uint>> &rings,
                const Expr<Buffer<uint>> &tails,
                const Expr<Buffer<uint>> &join_counters,
                const luisa::unordered_map<size_t, Expr<ByteBuffer>> &buf_exprs,
                const Var<Args> &...k_args) noexcept {
                const auto &dom = _plan.domains[d];
                const auto &dom_buf = buf_exprs.at(d);
                const auto &d0_free_q = _plan.queues[_plan.domains[0].free_queue_id];
                const CoroGraph::JoinEdge *owner_je =
                    (d > 0u && dom.owner_join_edge_idx < _plan.join_edges.size()) ?
                        &_plan.join_edges[dom.owner_join_edge_idx] :
                        nullptr;
                const bool has_routed_cuts = std::any_of(
                    shared_ext_cuts[d].begin(), shared_ext_cuts[d].end(),
                    [](const SharedCutGroup &g) noexcept { return !g.uniform_queue; });
                UInt3 spill_q_desc = def(make_uint3(0u, 1u, 0u));
                Bool spill_route_valid = def(false);

                auto ensure_slot = [&]() noexcept {
                    if (d == 0u) {
                        $if (!has_slot) {
                            auto fpos = tails.atomic(_plan.d0_free_head_tail_index).fetch_add(1u);
                            slot = rings.read(d0_free_q.ring_base + (fpos % d0_free_q.ring_cap));
                            has_slot = true;
                        };
                    }
                };

                auto emit_after_step = [&](size_t from_ni) noexcept {
                    auto raw_next = def(frame.target_token);
                    // 1. Active extension cuts outgoing from `from_ni`.
                    for (const auto &ce : node_ext_cuts[from_ni]) {
                        $if ((!spilled) & (raw_next == ce.raw_token)) {
                            ensure_slot();
                            frame.target_token = ce.resume_token;
                            coro_frame_store(
                                dom_buf, slot, dom.capacity, frame, dom.layout, soa,
                                luisa::span{ce.spill_fields}, false, false);
                            _emit_enqueue(rings, tails, _plan.queues[ce.queue_id], slot);
                            spilled = true;
                        };
                    }
                    // 1b. Routed multi-source shared extension cuts outgoing from `from_ni`:
                    //     only record this source's destination queue descriptor; the single
                    //     shared frame-store + enqueue runs in `emit_shared_after_step()`.
                    if (!node_routed_cuts[from_ni].empty()) {
                        $if (!spilled) {
                            if (node_routed_cuts[from_ni].size() == 1u) {
                                const auto &rc = node_routed_cuts[from_ni].front();
                                const auto &rq = _plan.queues[rc.queue_id];
                                $if (raw_next == rc.raw_token) {
                                    spill_q_desc = make_uint3(rq.ring_base, rq.ring_cap, rq.tail_index);
                                    spill_route_valid = true;
                                };
                            } else {
                                auto sw = switch_(raw_next);
                                for (const auto &rc : node_routed_cuts[from_ni]) {
                                    const auto &rq = _plan.queues[rc.queue_id];
                                    sw = std::move(sw).case_(rc.raw_token, [&, rq] {
                                        spill_q_desc =
                                            make_uint3(rq.ring_base, rq.ring_cap, rq.tail_index);
                                        spill_route_valid = true;
                                    });
                                }
                                std::move(sw).default_([] {});
                            }
                        };
                    }
                    // 2. Cut-bearing $spawn admit / stolen-job join in domain `d`.
                    const auto &gn = _plan.nodes[from_ni];
                    for (size_t se_i = 0u; se_i < _plan.spawn_sites.size(); ++se_i) {
                        if (!_site_needs_cut[se_i]) { continue; }
                        const auto &site = _plan.spawn_sites[se_i];
                        if (site.parent_domain_id != d) { continue; }
                        const size_t admit_target = site.has_stolen_job ?
                                                        *site.stolen_entry_node_index :
                                                        site.after_spawn_node_index;
                        if (std::find(gn.targets.begin(), gn.targets.end(), admit_target) !=
                            gn.targets.end()) {
                            luisa::vector<size_t> extra{6u};
                            auto admit_fields = detail::fused_plan_live_fields_for_node(
                                _plan, d, admit_target, soa, extra);
                            const uint32_t resume_tok = _trigger_tokens[admit_target];
                            $if ((!spilled) & (raw_next == site.spawn_token)) {
                                ensure_slot();
                                frame.target_token = resume_tok;
                                coro_frame_store(
                                    dom_buf, slot, dom.capacity, frame, dom.layout, soa,
                                    luisa::span{admit_fields}, false, false);
                                _emit_enqueue(
                                    rings, tails, _plan.queues[site.spawner_queue_id], slot);
                                spilled = true;
                            };
                        }
                        if (site.has_stolen_job && site.is_joined &&
                            std::find(gn.targets.begin(), gn.targets.end(),
                                      site.after_spawn_node_index) != gn.targets.end()) {
                            luisa::vector<size_t> extra{6u};
                            auto join_fields = detail::fused_plan_live_fields_for_node(
                                _plan, d, site.after_spawn_node_index, soa,
                                extra, site.sibling_wb_parent_fields);
                            const uint32_t after_tok = _trigger_tokens[site.after_spawn_node_index];
                            $if ((!spilled) & (raw_next == site.join_token)) {
                                frame.target_token = after_tok;
                                coro_frame_store(
                                    dom_buf, slot, dom.capacity, frame, dom.layout, soa,
                                    luisa::span{join_fields}, false, false);
                                auto old = join_counters.atomic(
                                                            site.join_counter_offset + slot)
                                               .fetch_sub(1u);
                                $if (old == 1u) {
                                    _emit_enqueue(
                                        rings, tails, _plan.queues[dom.resume_queue_id], slot);
                                };
                                spilled = true;
                            };
                        }
                    }
                    // 3. Joined child exit in child domains (`d > 0`).
                    if (owner_je != nullptr &&
                        std::find(gn.targets.begin(), gn.targets.end(),
                                  owner_je->child_exit_node_index) != gn.targets.end()) {
                        const size_t pd = owner_je->parent_domain_id;
                        const auto &pdom = _plan.domains[pd];
                        const auto &pbuf = buf_exprs.at(pd);
                        const auto &site = _plan.spawn_sites[dom.owner_spawn_edge_idx];
                        const auto &free_q = _plan.queues[dom.free_queue_id];
                        const uint32_t exit_tok = static_cast<uint32_t>(owner_je->child_exit_token);
                        const uint32_t after_tok = _trigger_tokens[owner_je->after_spawn_node_index];
                        $if ((!spilled) & (raw_next == exit_tok)) {
                            auto *fb = luisa::compute::detail::FunctionBuilder::current();
                            auto *ps_expr = _read_physical_field_expr(
                                dom_buf, slot, dom.capacity, dom.frame_desc,
                                dom.layout, soa, *dom.parent_slot_field);
                            UInt parent_slot = Expr<uint>{ps_expr};
                            for (const auto &wb : owner_je->writeback_mappings) {
                                const Type *wb_type =
                                    dom.frame_desc.frame_field_type(wb.child_field_index);
                                const Expression *val_expr = fb->member(
                                    wb_type, frame.expression(), wb.child_field_index);
                                _write_physical_field_expr(
                                    pbuf, parent_slot, pdom.capacity, pdom.layout, soa,
                                    wb.parent_field_index, val_expr);
                            }
                            _emit_enqueue(rings, tails, free_q, slot);
                            auto old = join_counters.atomic(
                                                        site.join_counter_offset + parent_slot)
                                           .fetch_sub(1u);
                            $if (old == 1u) {
                                coro_frame_write_field(
                                    pbuf, parent_slot, pdom.capacity, pdom.layout,
                                    soa, 6u, after_tok);
                                _emit_enqueue(
                                    rings, tails, _plan.queues[pdom.resume_queue_id], parent_slot);
                            };
                            spilled = true;
                        };
                    }
                };

                auto emit_shared_after_step = [&]() noexcept {
                    if (shared_ext_cuts[d].empty()) { return; }
                    auto emit_group = [&](const SharedCutGroup &ce) noexcept {
                        auto do_spill = [&]() noexcept {
                            ensure_slot();
                            frame.target_token = ce.resume_token;
                            coro_frame_store(
                                dom_buf, slot, dom.capacity, frame, dom.layout, soa,
                                luisa::span{ce.spill_fields}, false, false);
                            if (ce.uniform_queue) {
                                _emit_enqueue(rings, tails, _plan.queues[ce.queue_id], slot);
                            } else {
                                auto pos = tails.atomic(spill_q_desc.z).fetch_add(1u);
                                rings.write(spill_q_desc.x + (pos % spill_q_desc.y), slot);
                            }
                            spilled = true;
                        };
                        if (ce.uniform_queue) {
                            do_spill();
                        } else {
                            $if (spill_route_valid) {
                                do_spill();
                            };
                        }
                    };
                    $if ((!spilled) & (!frame.is_terminated())) {
                        auto raw_next = def(frame.target_token);
                        if (shared_ext_cuts[d].size() == 1u) {
                            const auto &ce = shared_ext_cuts[d].front();
                            $if (raw_next == ce.raw_token) {
                                emit_group(ce);
                            };
                        } else {
                            auto sw = switch_(raw_next);
                            for (const auto &ce : shared_ext_cuts[d]) {
                                sw = std::move(sw).case_(ce.raw_token, [&] {
                                    emit_group(ce);
                                });
                            }
                            std::move(sw).default_([] {});
                        }
                    };
                };

                auto emit_continuation_switch = [&]() noexcept {
                    auto dispatch = switch_(frame.target_token);
                    for (size_t ni = 0u; ni < _plan.nodes.size(); ++ni) {
                        const auto &n = _plan.nodes[ni];
                        if (n.domain_id != d ||
                            ni == dom.entry_node_index ||
                            n.role != CoroGraph::Node::Role::continuation ||
                            !_subroutines[ni]) {
                            continue;
                        }
                        const size_t reg_se = [&]() noexcept -> size_t {
                            for (size_t se_i = 0u; se_i < _plan.spawn_sites.size(); ++se_i) {
                                if (_site_needs_cut[se_i]) { continue; }
                                const auto &se = _plan.spawn_edges[se_i];
                                if (se.parent_domain_id == d &&
                                    se.after_spawn_node_index == ni) {
                                    return se_i;
                                }
                            }
                            return _plan.spawn_sites.size();
                        }();
                        dispatch = std::move(dispatch).case_(
                            _trigger_tokens[ni], [&, ni, reg_se] {
                                if (reg_se < _plan.spawn_sites.size()) {
                                    detail::run_register_spawn_jobs<RegisterSpawnGraphView, Args...>(
                                        view, reg_se, frame, k_args...);
                                }
                                frame.target_token = CoroFrame::TERMINAL_TOKEN;
                                _subroutines[ni](frame, k_args...);
                                emit_after_step(ni);
                            });
                    }
                    std::move(dispatch).default_([&] {
                        frame.target_token = CoroFrame::TERMINAL_TOKEN;
                    });
                };

                auto entered = def(d != 0u);
                $while ((!spilled) & (!frame.is_terminated())) {
                    if (has_routed_cuts) {
                        spill_route_valid = false;
                    }
                    if (d == 0u) {
                        $if ((!entered) & (!has_slot)) {
                            entered = true;
                            frame.target_token = CoroFrame::TERMINAL_TOKEN;
                            _subroutines[0u](frame, k_args...);
                            emit_after_step(0u);
                        } $else {
                            entered = true;
                            emit_continuation_switch();
                        };
                    } else {
                        emit_continuation_switch();
                    }
                    emit_shared_after_step();
                };
            };

        // 4. Unified Domain-0 entry + resume kernel.
        //    Entry and Domain-0 resume share the single continuation switch loop
        //    behind a wave-uniform `entry_desc.w != 0u` branch, avoiding compiling
        //    every Domain-0 continuation twice while keeping the entry fast path
        //    register-resident with zero frame spills unless a cut is taken.
        {
            luisa::vector<std::pair<uint32_t, luisa::vector<size_t>>> entry_loads;
            for (size_t ni : domain_cut_entry_nodes[0]) {
                auto fields = detail::fused_plan_live_fields_for_node(_plan, 0u, ni, soa);
                entry_loads.emplace_back(_trigger_tokens[ni], std::move(fields));
            }
            auto *d0_buf_ptr = &_frame_buffers[0];
            auto *jc_ptr = &_join_counters;
            Kernel1D domain0_k =
                [this, emit_domain_body, soa, d0_buf_ptr, jc_ptr,
                 entry_loads = std::move(entry_loads)](
                    BufferUInt external_indices, BufferUInt rings,
                    BufferUInt tails, UInt4 index_desc, UInt4 entry_desc,
                    Var<Args>... k_args) noexcept {
                    set_block_size(_config.execution_block_size);
                    auto x = dispatch_x();
                    $if (x >= index_desc.w) { $return(); };

                    const auto &dom_ref = _plan.domains[0];
                    luisa::unordered_map<size_t, Expr<ByteBuffer>> buf_exprs;
                    buf_exprs.emplace(0u, Expr<ByteBuffer>{*d0_buf_ptr});
                    const auto &dom_buf = buf_exprs.at(0u);

                    auto frame = CoroFrame::create(&dom_ref.frame_desc);
                    auto slot = def(0u);
                    auto has_slot = def(false);
                    auto spilled = def(false);

                    $if (entry_desc.w != 0u) {
                        auto logical_id = _dispatch_id_from_linear_index(
                            index_desc.z + x, entry_desc.xyz());
                        frame.coro_id = logical_id;
                        frame.dispatch_size_x = entry_desc.x;
                        frame.dispatch_size_y = entry_desc.y;
                        frame.dispatch_size_z = entry_desc.z;
                        frame.target_token = 0u;
                    } $else {
                        $if (index_desc.y != 0u) {
                            auto rcap = compute::max(index_desc.y, 1u);
                            slot = rings.read(index_desc.x + ((index_desc.z + x) % rcap));
                        } $else {
                            slot = external_indices.read(index_desc.x + x);
                        };
                        auto start_tok = coro_frame_read_field<uint>(
                            dom_buf, slot, dom_ref.capacity, dom_ref.layout, soa, 6u);
                        if (entry_loads.size() == 1u) {
                            if (!entry_loads.front().second.empty()) {
                                coro_frame_load_into(
                                    frame, dom_buf, slot, dom_ref.capacity, dom_ref.layout, soa,
                                    luisa::span{entry_loads.front().second}, false, false);
                            }
                        } else if (!entry_loads.empty()) {
                            auto sw = switch_(start_tok);
                            for (const auto &[tok, fields] : entry_loads) {
                                if (fields.empty()) { continue; }
                                sw = std::move(sw).case_(tok, [&, fields = fields] {
                                    coro_frame_load_into(
                                        frame, dom_buf, slot, dom_ref.capacity, dom_ref.layout, soa,
                                        luisa::span{fields}, false, false);
                                });
                            }
                            std::move(sw).default_([] {});
                        }
                        frame.target_token = start_tok;
                        has_slot = true;
                    };

                    emit_domain_body(
                        0u, frame, slot, has_slot, spilled,
                        rings, tails, Expr<Buffer<uint>>{*jc_ptr},
                        buf_exprs, k_args...);
                    $if ((!spilled) & has_slot & frame.is_terminated()) {
                        _emit_enqueue(rings, tails, _plan.queues[dom_ref.free_queue_id], slot);
                    };
                };
            enqueue_compile(
                _domain0_shader, std::move(domain0_k),
                detail::coro_scheduler_shader_option(_config.shader_option, "fused_d0"),
                "fused_d0");
        }

        // 5. One fused resume kernel per active child domain `d` (1..G-1).
        _resume_shaders.resize(G);
        for (size_t d = 1u; d < G; ++d) {
            if (!_domain_active[d]) { continue; }
            const auto &dom = _plan.domains[d];
            luisa::unordered_map<size_t, ByteBuffer *> needed_bufs;
            needed_bufs.emplace(d, &_frame_buffers[d]);

            // Collect all omitted shared_read fields of child domain `d` to load once at entry.
            luisa::vector<std::pair<size_t, detail::FusedResolvedField>> anc_reads;
            if (d > 0u) {
                for (size_t f = 0u; f < dom.omitted_field_flags.size(); ++f) {
                    if (!detail::fused_plan_is_field_omitted(_plan, d, f, soa)) { continue; }
                    auto rf = detail::fused_plan_resolve_field(_plan, d, f, soa);
                    needed_bufs.emplace(rf.domain_id, &_frame_buffers[rf.domain_id]);
                    for (size_t hd : rf.hop_domains) {
                        needed_bufs.emplace(hd, &_frame_buffers[hd]);
                        needed_bufs.emplace(_plan.domains[hd].parent_domain_id,
                                            &_frame_buffers[_plan.domains[hd].parent_domain_id]);
                    }
                    anc_reads.emplace_back(f, std::move(rf));
                }
                if (dom.owner_join_edge_idx < _plan.join_edges.size()) {
                    const size_t pd = _plan.join_edges[dom.owner_join_edge_idx].parent_domain_id;
                    needed_bufs.emplace(pd, &_frame_buffers[pd]);
                }
            }

            // Collect per-entry-node local load fields.
            luisa::vector<std::pair<uint32_t, luisa::vector<size_t>>> entry_loads;
            for (size_t ni : domain_cut_entry_nodes[d]) {
                auto fields = detail::fused_plan_live_fields_for_node(_plan, d, ni, soa);
                entry_loads.emplace_back(_trigger_tokens[ni], std::move(fields));
            }

            auto *jc_ptr = &_join_counters;
            Kernel1D resume_k =
                [this, emit_domain_body, d, soa, jc_ptr,
                 needed_bufs = std::move(needed_bufs),
                 anc_reads = std::move(anc_reads),
                 entry_loads = std::move(entry_loads)](
                    BufferUInt external_indices, BufferUInt rings,
                    BufferUInt tails, UInt4 index_desc,
                    Var<Args>... k_args) noexcept {
                    set_block_size(_config.execution_block_size);
                    auto x = dispatch_x();
                    $if (x >= index_desc.w) { $return(); };
                    auto slot = def(0u);
                    $if (index_desc.y != 0u) {
                        auto rcap = compute::max(index_desc.y, 1u);
                        slot = rings.read(index_desc.x + ((index_desc.z + x) % rcap));
                    } $else {
                        slot = external_indices.read(index_desc.x + x);
                    };

                    const auto &dom_ref = _plan.domains[d];
                    luisa::unordered_map<size_t, Expr<ByteBuffer>> buf_exprs;
                    for (auto [di, bptr] : needed_bufs) {
                        buf_exprs.emplace(di, Expr<ByteBuffer>{*bptr});
                    }
                    const auto &dom_buf = buf_exprs.at(d);
                    auto start_tok = coro_frame_read_field<uint>(
                        dom_buf, slot, dom_ref.capacity, dom_ref.layout, soa, 6u);

                    auto frame = CoroFrame::create(&dom_ref.frame_desc);
                    if (entry_loads.size() == 1u) {
                        if (!entry_loads.front().second.empty()) {
                            coro_frame_load_into(
                                frame, dom_buf, slot, dom_ref.capacity, dom_ref.layout, soa,
                                luisa::span{entry_loads.front().second}, false, false);
                        }
                    } else if (!entry_loads.empty()) {
                        auto sw = switch_(start_tok);
                        for (const auto &[tok, fields] : entry_loads) {
                            if (fields.empty()) { continue; }
                            sw = std::move(sw).case_(tok, [&, fields = fields] {
                                coro_frame_load_into(
                                    frame, dom_buf, slot, dom_ref.capacity, dom_ref.layout, soa,
                                    luisa::span{fields}, false, false);
                            });
                        }
                        std::move(sw).default_([] {});
                    }
                    if (!anc_reads.empty()) {
                        auto *fb = luisa::compute::detail::FunctionBuilder::current();
                        luisa::unordered_map<size_t, UInt> cached_anc;
                        for (const auto &[child_f, rf] : anc_reads) {
                            const auto &anc_dom = _plan.domains[rf.domain_id];
                            const Type *ftype = dom_ref.frame_desc.frame_field_type(child_f);
                            UInt anc_slot = _resolve_ancestor_slot(
                                rf.hop_domains, slot, buf_exprs, cached_anc);
                            auto *val_expr = _read_physical_field_expr(
                                buf_exprs.at(rf.domain_id), anc_slot, anc_dom.capacity,
                                anc_dom.frame_desc, anc_dom.layout, soa, rf.field_index);
                            auto *member = fb->member(ftype, frame.expression(), child_f);
                            fb->assign(member, val_expr);
                        }
                    }
                    frame.target_token = start_tok;

                    auto has_slot = def(true);
                    auto spilled = def(false);
                    emit_domain_body(
                        d, frame, slot, has_slot, spilled,
                        rings, tails, Expr<Buffer<uint>>{*jc_ptr},
                        buf_exprs, k_args...);
                    $if ((!spilled) & frame.is_terminated()) {
                        _emit_enqueue(rings, tails, _plan.queues[dom_ref.free_queue_id], slot);
                    };
                };
            enqueue_compile(
                _resume_shaders[d], std::move(resume_k),
                detail::coro_scheduler_shader_option(
                    _config.shader_option, luisa::format("fused_resume_d{}", d)),
                luisa::format("fused_resume_d{}", d));
        }

        detail::coro_scheduler_compile_shaders(
            pending_compilations, _config.shader_compile_threads);
        _subroutines.clear();
        _finalized = true;
    }

    void _finalize_handlers_and_compile() noexcept {
        if (_finalized) { return; }
        const size_t G = _plan.domains.size();
        _async_domain_names.clear();
        _domain_max_async_slots.clear();
        _global_async_max_slots = _effective_async_max_slots(_config, _plan.has_extensions);
        _boundary_entry_queue.assign(_boundaries.size(), detail::kFusedInvalidQueue);
        luisa::vector<uint8_t> domain_has_cut(G, 0u);
        bool any_active_handler = false;

        for (size_t bi = 0u; bi < _boundaries.size(); ++bi) {
            const auto &b = _boundaries[bi];
            if (b.extensions.empty()) { continue; }
            luisa::vector<size_t> active;
            for (size_t si = 0u; si < _ext_stages.size(); ++si) {
                auto &reg = _ext_stages[si];
                if (reg.stage.boundary != &b) { continue; }
                const auto *ext = reg.stage.extension;
                if (reg.handler != nullptr) {
                    active.emplace_back(si);
                    continue;
                }
                LUISA_ASSERT(ext != nullptr, "Coroutine Extension stage is null.");
                LUISA_ASSERT(
                    ext->is_annotation(),
                    "FusedCoroScheduler has no handler for semantic Extension '{}' v{} at boundary {}.",
                    ext->schema(), ext->version(), b.index);
                LUISA_ASSERT(
                    reg.stage.dataflow->def.slots.empty(),
                    "Unhandled coroutine annotation '{}' at boundary {} writes frame state.",
                    ext->schema(), b.index);
                switch (ext->fallback()) {
                    case CoroSuspendFallback::ignore: break;
                    case CoroSuspendFallback::warn:
                        LUISA_WARNING(
                            "FusedCoroScheduler ignoring annotation '{}' v{} at boundary {}.",
                            ext->schema(), ext->version(), b.index);
                        break;
                    case CoroSuspendFallback::reject:
                        LUISA_ERROR_WITH_LOCATION(
                            "FusedCoroScheduler missing required annotation handler '{}' v{} at boundary {}.",
                            ext->schema(), ext->version(), b.index);
                }
            }
            if (active.empty()) { continue; }
            any_active_handler = true;
            const size_t d = _plan.boundary_domains[bi];
            domain_has_cut[d] = 1u;
            _boundary_entry_queue[bi] = _ext_stages[active.front()].queue_id;
            const uint32_t resume_q = _plan.domains[d].resume_queue_id;
            for (size_t k = 0u; k < active.size(); ++k) {
                auto &reg = _ext_stages[active[k]];
                reg.execution = reg.handler->execution();
                reg.is_blocking_async =
                    reg.execution == WavefrontCoroExtensionExecution::blocking_async;
                if (reg.is_blocking_async) {
                    luisa::string domain_name;
                    if (!reg.handler->async_domain().empty()) {
                        domain_name = luisa::string{reg.handler->async_domain()};
                    } else if (reg.stage.dataflow != nullptr &&
                               !reg.stage.dataflow->async_domain.empty()) {
                        domain_name = reg.stage.dataflow->async_domain;
                    } else {
                        domain_name = luisa::format("__fused_stage_{}", active[k]);
                    }
                    auto it = std::find(_async_domain_names.begin(),
                                        _async_domain_names.end(), domain_name);
                    size_t dom_idx = 0u;
                    if (it == _async_domain_names.end()) {
                        dom_idx = _async_domain_names.size();
                        _async_domain_names.emplace_back(std::move(domain_name));
                        _domain_max_async_slots.emplace_back(
                            std::max<uint>(1u, _global_async_max_slots));
                    } else {
                        dom_idx = static_cast<size_t>(it - _async_domain_names.begin());
                    }
                    const uint handler_max =
                        std::max<uint>(1u, reg.handler->max_async_in_flight_batches());
                    _domain_max_async_slots[dom_idx] =
                        std::min(_domain_max_async_slots[dom_idx], handler_max);
                    reg.async_domain_index = dom_idx;
                }
                reg.next_queue_id = (k + 1u < active.size()) ?
                                        _ext_stages[active[k + 1u]].queue_id :
                                        resume_q;
            }
            size_t suffix = active.size();
            while (suffix > 0u &&
                   _ext_stages[active[suffix - 1u]].execution ==
                       WavefrontCoroExtensionExecution::before_resume) {
                --suffix;
            }
            for (size_t k = 0u; k < suffix; ++k) {
                LUISA_ASSERT(
                    _ext_stages[active[k]].execution !=
                        WavefrontCoroExtensionExecution::before_resume,
                    "Independent Extension follows a before-resume annotation at boundary {}.",
                    b.index);
            }
            if (suffix < active.size()) {
                luisa::vector<size_t> chain(
                    active.begin() + static_cast<std::ptrdiff_t>(suffix),
                    active.end());
                _ext_stages[chain.front()].before_resume_chain = std::move(chain);
            }
        }

        if (!any_active_handler) {
            _compile_zero_cut_shader();
            return;
        }

        // Propagate cut-bearing domains bottom-up; mark cut-bearing $spawn sites.
        auto active_info = detail::fused_plan_active_domains(_plan, domain_has_cut);
        _domain_active = std::move(active_info.domain_active);
        _site_needs_cut = std::move(active_info.site_needs_cut);

        _compile_cut_runtime();
    }

    void _dispatch(
        Stream &stream, uint3 dispatch_size,
        compute::detail::prototype_to_shader_invocation_t<Args>... args) noexcept override {
        _finalize_handlers_and_compile();
        _has_dispatched = true;

        const bool report_stats =
            _config.report_stats ||
            std::getenv("LUISA_CORO_WAVEFRONT_STATS") != nullptr;
        _last_dispatch_stats = FusedCoroDispatchStats{
            .collected = report_stats,
            .used_zero_cut_kernel = !_uses_cut_runtime};

        const uint64_t total_n64 =
            static_cast<uint64_t>(dispatch_size.x) *
            static_cast<uint64_t>(dispatch_size.y) *
            static_cast<uint64_t>(dispatch_size.z);
        if (total_n64 == 0ull) { return; }

        Clock dispatch_clock;
        if (!_uses_cut_runtime) {
            stream << _zero_cut_shader(args...).dispatch(dispatch_size);
            _last_dispatch_stats.iteration_count = 1u;
            _last_dispatch_stats.entry_dispatched = total_n64;
            if (report_stats) {
                stream.synchronize();
                _last_dispatch_stats.elapsed_ms = dispatch_clock.toc();
            }
            return;
        }

        LUISA_ASSERT(total_n64 <= std::numeric_limits<uint32_t>::max(),
                     "FusedCoroScheduler 1D dispatch exceeds uint32 range.");
        const uint32_t N = static_cast<uint32_t>(total_n64);
        const uint32_t active_cap0 = std::min<uint32_t>(_plan.domains[0].capacity, N);
        const size_t Q = _plan.queues.size();
        const uint32_t d0_free_q = _plan.domains[0].free_queue_id;

        struct AsyncBatch {
            size_t stage_idx{0u};
            uint32_t frame_count{0u};
            WavefrontCoroAsyncBatchTicket ticket{};
            Buffer<uint> indices_buffer;
        };
        luisa::vector<uint32_t> heads(Q, 0u);
        luisa::vector<uint32_t> tails(_plan.total_tail_slots, 0u);
        tails[d0_free_q] = active_cap0;
        tails[_plan.d0_free_head_tail_index] = 0u;
        for (size_t d = 1u; d < _plan.domains.size(); ++d) {
            if (_domain_active[d]) {
                tails[_plan.domains[d].free_queue_id] = _plan.domains[d].capacity;
            }
        }

        luisa::vector<AsyncBatch> in_flight_async;
        luisa::vector<Buffer<uint>> retired_async_buffers;
        luisa::vector<luisa::vector<uint32_t>> pending_uploads;
        luisa::vector<uint> domain_async_in_flight(_async_domain_names.size(), 0u);
        luisa::vector<luisa::vector<uint8_t>> domain_slot_busy(_async_domain_names.size());
        for (size_t d = 0u; d < _async_domain_names.size(); ++d) {
            const uint cap = (d < _domain_max_async_slots.size()) ?
                                 std::max<uint>(1u, _domain_max_async_slots[d]) :
                                 std::max<uint>(1u, _global_async_max_slots);
            domain_slot_busy[d].assign(cap, 0u);
        }

        auto cmds = CommandList::create(16u);
        auto flush_cmds = [&]() noexcept {
            if (!cmds.empty()) { stream << cmds.commit(); }
        };
        auto sync_cmds = [&]() noexcept {
            flush_cmds();
            stream.synchronize();
            pending_uploads.clear();
            retired_async_buffers.clear();
        };

        auto &init_tails = pending_uploads.emplace_back(tails);
        cmds << _tails.copy_from(luisa::span{init_tails});
        uint32_t init_n = std::max<uint32_t>(active_cap0, _plan.total_join_counter_slots);
        for (size_t d = 1u; d < _plan.domains.size(); ++d) {
            if (_domain_active[d]) {
                init_n = std::max(init_n, _plan.domains[d].capacity);
            }
        }
        cmds << _init_shader(_ring_slots, _join_counters, active_cap0).dispatch(init_n);

        uint32_t dispatched = 0u;
        uint32_t prev_d0_free_head = 0u;
        bool tails_dirty = false;
        uint64_t iteration = 0u;
        uint64_t entry_dispatched = 0u;
        uint64_t cut_spills = 0u;
        uint64_t resumed_count = 0u;
        uint64_t extension_count = 0u;
        auto &continuation_dispatch_seq = _continuation_dispatch_seq;
        auto &async_consumer_dispatch_seq = _async_consumer_dispatch_seq;
        luisa::vector<uint32_t> filtered_zero_streak(_ext_stages.size(), 0u);
        struct PendingFilteredCheck {
            size_t stage_idx{0u};
            uint32_t next_tail_index{0u};
            uint32_t prev_tail_value{0u};
        };
        luisa::vector<PendingFilteredCheck> pending_filtered_checks;
        uint64_t last_progress_remaining = std::numeric_limits<uint64_t>::max();
        uint32_t deferred_stall_rounds = 0u;
        uint32_t focus_slice_limit = 0u;

        auto q_count = [&](uint32_t qid) noexcept -> uint32_t {
            if (qid == d0_free_q) {
                return tails[d0_free_q] - tails[_plan.d0_free_head_tail_index];
            }
            return tails[qid] - heads[qid];
        };

        auto make_snapshot = [&]() noexcept -> WavefrontCoroSchedulerSnapshot {
            const uint32_t free0 = q_count(d0_free_q);
            const uint32_t active0 = active_cap0 >= free0 ? active_cap0 - free0 : 0u;
            uint deferred_frames = 0u;
            uint non_deferred_frames = 0u;
            uint non_deferred_largest = 0u;
            for (size_t qid = 0u; qid < Q; ++qid) {
                const auto &qq = _plan.queues[qid];
                if (qq.kind == detail::FusedQueueInfo::Kind::free_pool) { continue; }
                const uint c = q_count(static_cast<uint32_t>(qid));
                if (c == 0u) { continue; }
                bool is_def = false;
                if (qq.kind == detail::FusedQueueInfo::Kind::extension) {
                    const auto &r = _ext_stages[qq.owner_index];
                    is_def = r.handler != nullptr && r.handler->defer_while_other_queues_nonempty();
                }
                if (is_def) {
                    deferred_frames += c;
                } else {
                    non_deferred_frames += c;
                    non_deferred_largest = std::max(non_deferred_largest, c);
                }
            }
            return WavefrontCoroSchedulerSnapshot{
                .iteration = iteration,
                .active_frames = active0,
                .deferred_frames = deferred_frames,
                .non_deferred_frames = non_deferred_frames,
                .non_deferred_largest = non_deferred_largest,
                .unspawned_threads = N >= dispatched ? N - dispatched : 0u,
                .empty_frame_slots = free0,
                .active_frame_capacity = active_cap0,
                .refill_threshold = active_cap0 / 2u,
                .valid = true,
                .continuation_dispatch_seq = continuation_dispatch_seq,
                .async_consumer_dispatch_seq = async_consumer_dispatch_seq,
                .in_flight_async_batches = static_cast<uint>(in_flight_async.size()),
                .max_async_batch_slots = _global_async_max_slots};
        };

        auto notify_active_async_handlers = [&](bool waiting_for_progress) noexcept {
            if (in_flight_async.empty()) { return; }
            const auto snap = make_snapshot();
            luisa::vector<ExtensionHandler *> notified;
            notified.reserve(in_flight_async.size());
            for (const auto &b : in_flight_async) {
                auto *handler = _ext_stages[b.stage_idx].handler.get();
                if (handler == nullptr) { continue; }
                if (std::find(notified.begin(), notified.end(), handler) != notified.end()) {
                    continue;
                }
                notified.push_back(handler);
                handler->on_async_scheduler_progress(snap, waiting_for_progress);
            }
        };

        auto poll_async = [&](bool wait_one) noexcept -> bool {
            if (in_flight_async.empty()) { return false; }
            auto complete_batch = [&](size_t idx) noexcept -> bool {
                auto batch = std::move(in_flight_async[idx]);
                in_flight_async.erase(in_flight_async.begin() + static_cast<std::ptrdiff_t>(idx));
                auto &reg = _ext_stages[batch.stage_idx];
                const auto &dom = _plan.domains[reg.domain_id];
                auto idx_view = batch.indices_buffer.view(0u, batch.frame_count);
                const auto pub_snap = make_snapshot();
                {
                    detail::WavefrontCoroSchedulerSnapshotScope scope{pub_snap};
                    reg.handler->publish_async(WavefrontCoroAsyncPublishContext{
                        .stream = stream,
                        .command_list = cmds,
                        .frame_buffer = _frame_buffers[reg.domain_id].view(),
                        .frame_indices = idx_view,
                        .frame_count = batch.frame_count,
                        .frame_capacity = dom.capacity,
                        .stage = reg.stage,
                        .scheduler_snapshot = pub_snap,
                        .async_ticket = batch.ticket});
                }
                const auto &next_q = _plan.queues[reg.next_queue_id];
                bool use_filtered = false;
                if (reg.handler->supports_filtered_advance() && _advance_ready_flags) {
                    if (filtered_zero_streak[batch.stage_idx] >= 2u) {
                        filtered_zero_streak[batch.stage_idx] = 0u;
                    } else {
                        use_filtered = true;
                    }
                }
                if (use_filtered) {
                    reg.handler->encode_advance_filter(WavefrontCoroAdvanceFilterContext{
                        .stream = stream,
                        .command_list = cmds,
                        .frame_buffer = _frame_buffers[reg.domain_id].view(),
                        .frame_indices = idx_view,
                        .ready_flags = _advance_ready_flags.view(0u, batch.frame_count),
                        .frame_count = batch.frame_count,
                        .frame_capacity = dom.capacity,
                        .stage = reg.stage});
                    const auto &retry_q = _plan.queues[reg.queue_id];
                    cmds << _enqueue_filtered_shader(
                                idx_view, _advance_ready_flags.view(0u, batch.frame_count),
                                _ring_slots, _tails,
                                make_uint4(next_q.ring_base, next_q.ring_cap, next_q.tail_index, batch.frame_count),
                                make_uint4(retry_q.ring_base, retry_q.ring_cap, retry_q.tail_index, batch.frame_count))
                                .dispatch(batch.frame_count);
                    pending_filtered_checks.emplace_back(PendingFilteredCheck{
                        .stage_idx = batch.stage_idx,
                        .next_tail_index = next_q.tail_index,
                        .prev_tail_value = tails[next_q.tail_index]});
                } else {
                    cmds << _enqueue_contiguous_shader(
                                idx_view, _ring_slots, _tails,
                                make_uint4(next_q.ring_base, next_q.ring_cap, next_q.tail_index, batch.frame_count))
                                .dispatch(batch.frame_count);
                }
                extension_count += batch.frame_count;
                const size_t adom = reg.async_domain_index;
                if (adom < domain_async_in_flight.size() && domain_async_in_flight[adom] > 0u) {
                    --domain_async_in_flight[adom];
                }
                if (adom < domain_slot_busy.size() &&
                    batch.ticket.slot_index < domain_slot_busy[adom].size()) {
                    domain_slot_busy[adom][batch.ticket.slot_index] = 0u;
                }
                retired_async_buffers.emplace_back(std::move(batch.indices_buffer));
                tails_dirty = true;
                return use_filtered;
            };

            auto find_matching_batch = [&](size_t stage_idx,
                                           const WavefrontCoroAsyncBatchTicket &tk) noexcept -> size_t {
                if (!tk.valid()) {
                    for (size_t k = 0u; k < in_flight_async.size(); ++k) {
                        if (in_flight_async[k].stage_idx == stage_idx) { return k; }
                    }
                    return in_flight_async.size();
                }
                for (size_t k = 0u; k < in_flight_async.size(); ++k) {
                    const auto &b = in_flight_async[k];
                    if (b.stage_idx == stage_idx &&
                        b.ticket.slot_index == tk.slot_index &&
                        b.ticket.generation == tk.generation) {
                        return k;
                    }
                }
                return in_flight_async.size();
            };

            auto poll_ready_pass = [&]() noexcept -> bool {
                bool progressed_any = false;
                luisa::vector<ExtensionHandler *> rejected_handlers;
                for (;;) {
                    bool round_progressed = false;
                    for (size_t i = 0u; i < in_flight_async.size(); ++i) {
                        const size_t st_idx = in_flight_async[i].stage_idx;
                        auto *handler = _ext_stages[st_idx].handler.get();
                        if (handler == nullptr) { continue; }
                        if (std::find(rejected_handlers.begin(), rejected_handlers.end(), handler) !=
                            rejected_handlers.end()) {
                            continue;
                        }
                        WavefrontCoroAsyncBatchTicket ready_ticket{};
                        if (!handler->poll_async_ready(ready_ticket)) { continue; }
                        const size_t match = find_matching_batch(st_idx, ready_ticket);
                        if (match < in_flight_async.size()) {
                            const bool used_filtered = complete_batch(match);
                            progressed_any = true;
                            round_progressed = true;
                            // Drain ready continuations immediately after a filtered publish
                            // before another async batch can publish and evict them.
                            if (used_filtered) { return true; }
                            break;
                        }
                        rejected_handlers.push_back(handler);
                    }
                    if (!round_progressed) { break; }
                }
                return progressed_any;
            };

            bool any_completed = poll_ready_pass();
            if (!any_completed && wait_one && !in_flight_async.empty()) {
                flush_cmds();
                notify_active_async_handlers(true);
                any_completed = poll_ready_pass();
                if (!any_completed && !in_flight_async.empty()) {
                    const size_t st_idx = in_flight_async.front().stage_idx;
                    auto *handler = _ext_stages[st_idx].handler.get();
                    if (handler != nullptr) {
                        for (uint attempt = 0u; attempt < 64u && !in_flight_async.empty(); ++attempt) {
                            WavefrontCoroAsyncBatchTicket ready_ticket{};
                            if (!handler->wait_async_any(ready_ticket)) {
                                any_completed = poll_ready_pass();
                                break;
                            }
                            const size_t match = find_matching_batch(st_idx, ready_ticket);
                            if (match < in_flight_async.size()) {
                                static_cast<void>(complete_batch(match));
                                any_completed = true;
                                break;
                            }
                            // Another boundary sharing the same async domain may have become ready.
                            if (poll_ready_pass()) {
                                any_completed = true;
                                break;
                            }
                        }
                    }
                }
            }
            return any_completed;
        };

        auto step_queue = [&](bool allow_deferred) noexcept -> bool {
            uint32_t best_q = detail::kFusedInvalidQueue;
            uint32_t best_depth = 0u;
            uint32_t best_kind_prio = 0u;
            uint32_t best_count = 0u;
            for (size_t qid = 0u; qid < Q; ++qid) {
                const auto &q = _plan.queues[qid];
                if (q.kind == detail::FusedQueueInfo::Kind::free_pool) { continue; }
                const uint32_t c = q_count(static_cast<uint32_t>(qid));
                if (c == 0u) { continue; }
                if (q.kind == detail::FusedQueueInfo::Kind::spawner) {
                    if (allow_deferred) { continue; }
                    const auto &site = _plan.spawn_sites[q.owner_index];
                    uint32_t avail = std::numeric_limits<uint32_t>::max();
                    for (uint32_t cd : site.child_domains) {
                        avail = std::min(avail, q_count(_plan.domains[cd].free_queue_id));
                    }
                    if (avail == 0u) { continue; }
                } else if (q.kind == detail::FusedQueueInfo::Kind::extension) {
                    const auto &reg = _ext_stages[q.owner_index];
                    const bool is_def =
                        reg.handler != nullptr &&
                        reg.handler->defer_while_other_queues_nonempty();
                    if (is_def != allow_deferred) { continue; }
                    if (reg.is_blocking_async) {
                        if (_global_async_max_slots == 0u ||
                            in_flight_async.size() >= _global_async_max_slots ||
                            (focus_slice_limit != 0u && !in_flight_async.empty())) {
                            continue;
                        }
                        const size_t adom = reg.async_domain_index;
                        uint max_slots = (adom < _domain_max_async_slots.size()) ?
                                             _domain_max_async_slots[adom] :
                                             _global_async_max_slots;
                        max_slots = std::min(
                            max_slots,
                            std::max<uint>(1u, reg.handler->current_async_in_flight_limit()));
                        const uint cur = (adom < domain_async_in_flight.size()) ?
                                             domain_async_in_flight[adom] :
                                             0u;
                        if (cur >= max_slots) { continue; }
                    }
                } else if (allow_deferred) {
                    continue;
                }
                // Strictly drain ready resume continuations before launching another
                // extension batch at the same depth so newly loaded resident pages
                // are consumed before a larger retry queue can evict them.
                const uint32_t kind_prio =
                    (q.kind == detail::FusedQueueInfo::Kind::resume) ? 2u :
                    (q.kind == detail::FusedQueueInfo::Kind::spawner) ? 1u : 0u;
                bool better = false;
                if (best_q == detail::kFusedInvalidQueue || q.depth > best_depth) {
                    better = true;
                } else if (q.depth == best_depth) {
                    if (kind_prio != best_kind_prio) {
                        better = kind_prio > best_kind_prio;
                    } else if (allow_deferred &&
                               q.kind == detail::FusedQueueInfo::Kind::extension &&
                               _plan.queues[best_q].kind == detail::FusedQueueInfo::Kind::extension) {
                        const auto &cand_reg = _ext_stages[q.owner_index];
                        const auto &best_reg = _ext_stages[_plan.queues[best_q].owner_index];
                        if (cand_reg.is_self_loop != best_reg.is_self_loop) {
                            const bool cand_is_entry = !cand_reg.is_self_loop;
                            if (focus_slice_limit != 0u) {
                                // In narrow-cache focus recovery, finish already-started
                                // self-loop paths before admitting more entry paths.
                                better = !cand_is_entry;
                            } else {
                                const auto &entry_reg = cand_is_entry ? cand_reg : best_reg;
                                const uint32_t entry_c = cand_is_entry ? c : best_count;
                                const uint32_t self_c = cand_is_entry ? best_count : c;
                                const bool prefer_entry =
                                    (entry_reg.handler != nullptr &&
                                     entry_reg.handler->prefer_deferred_entry_drain()) ||
                                    (static_cast<uint64_t>(entry_c) * 8ull >=
                                     static_cast<uint64_t>(self_c));
                                better = cand_is_entry ? prefer_entry : !prefer_entry;
                            }
                        } else {
                            better = c > best_count;
                        }
                    } else {
                        better = c > best_count;
                    }
                }
                if (better) {
                    best_q = static_cast<uint32_t>(qid);
                    best_depth = q.depth;
                    best_kind_prio = kind_prio;
                    best_count = c;
                }
            }
            if (best_q == detail::kFusedInvalidQueue) { return false; }

            const auto &q = _plan.queues[best_q];
            if (q.kind == detail::FusedQueueInfo::Kind::resume) {
                const uint32_t head = heads[best_q];
                const uint32_t count = q_count(best_q);
                heads[best_q] += count;
                if (q.domain_id == 0u) {
                    cmds << _domain0_shader(
                                _ext_scratch_indices, _ring_slots, _tails,
                                make_uint4(q.ring_base, q.ring_cap, head, count),
                                make_uint4(0u, 0u, 0u, 0u),
                                args...)
                                .dispatch(count);
                } else {
                    cmds << _resume_shaders[q.domain_id](
                                _ext_scratch_indices, _ring_slots, _tails,
                                make_uint4(q.ring_base, q.ring_cap, head, count),
                                args...)
                                .dispatch(count);
                }
                resumed_count += count;
                ++continuation_dispatch_seq;
                ++async_consumer_dispatch_seq;
                notify_active_async_handlers(false);
                tails_dirty = true;
                return true;
            }
            if (q.kind == detail::FusedQueueInfo::Kind::spawner) {
                const size_t se_i = q.owner_index;
                const auto &site = _plan.spawn_sites[se_i];
                uint32_t batch = q_count(best_q);
                luisa::vector<uint32_t> child_heads;
                child_heads.reserve(site.child_domains.size());
                for (uint32_t cd : site.child_domains) {
                    const uint32_t cfq = _plan.domains[cd].free_queue_id;
                    batch = std::min(batch, q_count(cfq));
                    child_heads.emplace_back(heads[cfq]);
                }
                const uint32_t sp_head = heads[best_q];
                heads[best_q] += batch;
                for (uint32_t cd : site.child_domains) {
                    heads[_plan.domains[cd].free_queue_id] += batch;
                }
                auto &staged = pending_uploads.emplace_back(std::move(child_heads));
                auto ch_view = _admit_child_heads.view(site.child_heads_offset, staged.size());
                cmds << ch_view.copy_from(luisa::span{staged})
                     << _admit_shaders[se_i](
                            _ring_slots, _tails, _join_counters,
                            ch_view, sp_head, batch)
                            .dispatch(batch);
                tails_dirty = true;
                return true;
            }

            // Extension stage.
            const size_t si = q.owner_index;
            auto &reg = _ext_stages[si];
            const auto &dom = _plan.domains[reg.domain_id];
            const uint32_t head = heads[best_q];
            const uint32_t full_count = q_count(best_q);
            if (allow_deferred) {
                uint64_t cur_remaining = (N >= dispatched) ? (N - dispatched) : 0ull;
                for (size_t qid = 0u; qid < Q; ++qid) {
                    if (_plan.queues[qid].kind != detail::FusedQueueInfo::Kind::free_pool) {
                        cur_remaining += q_count(static_cast<uint32_t>(qid));
                    }
                }
                for (const auto &b : in_flight_async) {
                    cur_remaining += b.frame_count;
                }
                if (cur_remaining < last_progress_remaining) {
                    last_progress_remaining = cur_remaining;
                    deferred_stall_rounds = 0u;
                    if (focus_slice_limit != 0u) {
                        const uint32_t grown =
                            focus_slice_limit <= (dom.capacity / 2u) ? (focus_slice_limit * 2u) : dom.capacity;
                        focus_slice_limit = (grown >= dom.capacity) ? 0u : grown;
                    }
                } else {
                    ++deferred_stall_rounds;
                    const uint32_t threshold = (focus_slice_limit == 0u) ? 16u : 8u;
                    if (deferred_stall_rounds >= threshold) {
                        deferred_stall_rounds = 0u;
                        const uint32_t base = (focus_slice_limit == 0u) ? full_count : focus_slice_limit;
                        focus_slice_limit = std::max<uint32_t>(1u, base / 2u);
                    }
                }
            }
            const bool use_focus_slice =
                allow_deferred && focus_slice_limit != 0u &&
                in_flight_async.empty() && full_count > focus_slice_limit;
            const uint32_t count = use_focus_slice ? focus_slice_limit : full_count;
            uint32_t slice_head = head;
            if (use_focus_slice) {
                // Pop a small working set from the tail (LIFO) so re-spilled retries
                // return to the tail and finish without thrashing against parked frames.
                slice_head = tails[best_q] - count;
                tails[best_q] = slice_head;
            } else {
                heads[best_q] += count;
            }
            const auto snap = make_snapshot();

            if (reg.is_blocking_async) {
                auto indices_buf = _device->create_buffer<uint>(count);
                cmds << _unwrap_ring_shader(
                            _ring_slots, indices_buf,
                            make_uint4(q.ring_base, q.ring_cap, slice_head, count))
                            .dispatch(count);
                if (use_focus_slice) {
                    auto &staged_tails = pending_uploads.emplace_back(tails);
                    cmds << _tails.copy_from(luisa::span{staged_tails});
                }
                const size_t adom = reg.async_domain_index;
                uint max_slots = (adom < _domain_max_async_slots.size()) ?
                                     _domain_max_async_slots[adom] :
                                     std::max<uint>(1u, _global_async_max_slots);
                max_slots = std::min(
                    max_slots,
                    std::max<uint>(1u, reg.handler->current_async_in_flight_limit()));
                uint picked_slot = max_slots;
                if (adom < domain_slot_busy.size()) {
                    auto &busy = domain_slot_busy[adom];
                    const uint limit = std::min<uint>(max_slots, static_cast<uint>(busy.size()));
                    for (uint s = 0u; s < limit; ++s) {
                        if (busy[s] == 0u) {
                            picked_slot = s;
                            break;
                        }
                    }
                }
                LUISA_ASSERT(picked_slot < max_slots,
                             "Fused async slot table exhausted for stage {} (async_domain={}).",
                             si, adom);
                const WavefrontCoroAsyncBatchTicket ticket{
                    .slot_index = picked_slot,
                    .generation = ++_next_async_generation};
                CommandList *h_cmds = reg.handler->supports_command_list() ? &cmds : nullptr;
                if (h_cmds == nullptr) { flush_cmds(); }
                bool accepted = false;
                {
                    detail::WavefrontCoroSchedulerSnapshotScope scope{snap};
                    accepted = reg.handler->submit_async(WavefrontCoroExtensionDispatchContext{
                        .stream = stream,
                        .frame_buffer = _frame_buffers[reg.domain_id].view(),
                        .frame_indices = indices_buf.view(0u, count),
                        .frame_count = count,
                        .frame_capacity = dom.capacity,
                        .logical_dispatch_size = dispatch_size,
                        .stage = reg.stage,
                        .command_list = h_cmds,
                        .source_queue_token = reg.queue_id,
                        .scan_count = dom.capacity,
                        .ungathered_scan = false,
                        .scheduler_snapshot = snap,
                        .async_ticket = ticket});
                }
                if (accepted) {
                    if (adom < domain_async_in_flight.size()) {
                        ++domain_async_in_flight[adom];
                    }
                    if (adom < domain_slot_busy.size() &&
                        picked_slot < domain_slot_busy[adom].size()) {
                        domain_slot_busy[adom][picked_slot] = 1u;
                    }
                    in_flight_async.emplace_back(AsyncBatch{
                        .stage_idx = si,
                        .frame_count = count,
                        .ticket = ticket,
                        .indices_buffer = std::move(indices_buf)});
                    return true;
                }
                const auto &next_q = _plan.queues[reg.next_queue_id];
                cmds << _enqueue_contiguous_shader(
                            indices_buf.view(0u, count), _ring_slots, _tails,
                            make_uint4(next_q.ring_base, next_q.ring_cap, next_q.tail_index, count))
                            .dispatch(count);
                extension_count += count;
                retired_async_buffers.emplace_back(std::move(indices_buf));
                tails_dirty = true;
                return true;
            }

            cmds << _unwrap_ring_shader(
                        _ring_slots, _ext_scratch_indices,
                        make_uint4(q.ring_base, q.ring_cap, slice_head, count))
                        .dispatch(count);
            if (use_focus_slice) {
                auto &staged_tails = pending_uploads.emplace_back(tails);
                cmds << _tails.copy_from(luisa::span{staged_tails});
            }
            auto indices = _ext_scratch_indices.view(0u, count);
            if (!reg.before_resume_chain.empty()) {
                for (size_t chain_si : reg.before_resume_chain) {
                    auto &st = _ext_stages[chain_si];
                    CommandList *h_cmds = st.handler->supports_command_list() ? &cmds : nullptr;
                    if (h_cmds == nullptr) { flush_cmds(); }
                    {
                        detail::WavefrontCoroSchedulerSnapshotScope scope{snap};
                        indices = st.handler->dispatch_queue(WavefrontCoroExtensionDispatchContext{
                            .stream = stream,
                            .frame_buffer = _frame_buffers[reg.domain_id].view(),
                            .frame_indices = indices,
                            .frame_count = count,
                            .frame_capacity = dom.capacity,
                            .logical_dispatch_size = dispatch_size,
                            .stage = st.stage,
                            .command_list = h_cmds,
                            .source_queue_token = reg.queue_id,
                            .scan_count = dom.capacity,
                            .ungathered_scan = false,
                            .scheduler_snapshot = snap});
                    }
                    extension_count += count;
                }
                if (reg.domain_id == 0u) {
                    cmds << _domain0_shader(
                                indices, _ring_slots, _tails,
                                make_uint4(0u, 0u, 0u, count),
                                make_uint4(0u, 0u, 0u, 0u),
                                args...)
                                .dispatch(count);
                } else {
                    cmds << _resume_shaders[reg.domain_id](
                                indices, _ring_slots, _tails,
                                make_uint4(0u, 0u, 0u, count),
                                args...)
                                .dispatch(count);
                }
                resumed_count += count;
                ++continuation_dispatch_seq;
                ++async_consumer_dispatch_seq;
                notify_active_async_handlers(false);
            } else {
                CommandList *h_cmds = reg.handler->supports_command_list() ? &cmds : nullptr;
                if (h_cmds == nullptr) { flush_cmds(); }
                {
                    detail::WavefrontCoroSchedulerSnapshotScope scope{snap};
                    indices = reg.handler->dispatch_queue(WavefrontCoroExtensionDispatchContext{
                        .stream = stream,
                        .frame_buffer = _frame_buffers[reg.domain_id].view(),
                        .frame_indices = indices,
                        .frame_count = count,
                        .frame_capacity = dom.capacity,
                        .logical_dispatch_size = dispatch_size,
                        .stage = reg.stage,
                        .command_list = h_cmds,
                        .source_queue_token = reg.queue_id,
                        .scan_count = dom.capacity,
                        .ungathered_scan = false,
                        .scheduler_snapshot = snap});
                }
                const auto &next_q = _plan.queues[reg.next_queue_id];
                bool use_sync_filtered = false;
                if (reg.handler->supports_filtered_advance() && _advance_ready_flags) {
                    if (filtered_zero_streak[si] >= 2u) {
                        filtered_zero_streak[si] = 0u;
                    } else {
                        use_sync_filtered = true;
                    }
                }
                if (use_sync_filtered) {
                    reg.handler->encode_advance_filter(WavefrontCoroAdvanceFilterContext{
                        .stream = stream,
                        .command_list = cmds,
                        .frame_buffer = _frame_buffers[reg.domain_id].view(),
                        .frame_indices = indices,
                        .ready_flags = _advance_ready_flags.view(0u, count),
                        .frame_count = count,
                        .frame_capacity = dom.capacity,
                        .stage = reg.stage});
                    cmds << _enqueue_filtered_shader(
                                indices, _advance_ready_flags.view(0u, count),
                                _ring_slots, _tails,
                                make_uint4(next_q.ring_base, next_q.ring_cap, next_q.tail_index, count),
                                make_uint4(q.ring_base, q.ring_cap, q.tail_index, count))
                                .dispatch(count);
                    pending_filtered_checks.emplace_back(PendingFilteredCheck{
                        .stage_idx = si,
                        .next_tail_index = next_q.tail_index,
                        .prev_tail_value = tails[next_q.tail_index]});
                } else {
                    cmds << _enqueue_contiguous_shader(
                                indices, _ring_slots, _tails,
                                make_uint4(next_q.ring_base, next_q.ring_cap, next_q.tail_index, count))
                                .dispatch(count);
                }
                extension_count += count;
            }
            tails_dirty = true;
            return true;
        };

        while (true) {
            ++iteration;
            if (tails_dirty) {
                cmds << _tails.copy_to(luisa::span{tails});
                sync_cmds();
                tails_dirty = false;
                const uint32_t cur_d0_free_head = tails[_plan.d0_free_head_tail_index];
                if (cur_d0_free_head >= prev_d0_free_head) {
                    cut_spills += cur_d0_free_head - prev_d0_free_head;
                }
                prev_d0_free_head = cur_d0_free_head;
                if (!pending_filtered_checks.empty()) {
                    for (const auto &chk : pending_filtered_checks) {
                        if (tails[chk.next_tail_index] == chk.prev_tail_value) {
                            ++filtered_zero_streak[chk.stage_idx];
                        } else {
                            filtered_zero_streak[chk.stage_idx] = 0u;
                        }
                    }
                    pending_filtered_checks.clear();
                }
            }

            if (poll_async(false)) { continue; }

            uint64_t total_active_queued = 0ull;
            for (size_t qid = 0u; qid < Q; ++qid) {
                if (_plan.queues[qid].kind != detail::FusedQueueInfo::Kind::free_pool) {
                    total_active_queued += q_count(static_cast<uint32_t>(qid));
                }
            }
            for (const auto &b : in_flight_async) {
                total_active_queued += b.frame_count;
            }
            if (dispatched == N && total_active_queued == 0ull) {
                sync_cmds();
                break;
            }

            // 1. Drain any ready non-deferred work (deepest child first).
            if (step_queue(false)) { continue; }

            // 2. Admit new threads on the fast register-resident entry path whenever
            //    domain-0 free slots are available, coalescing deferred misses across chunks.
            const uint32_t free0 = q_count(d0_free_q);
            if (dispatched < N && free0 > 0u) {
                const uint32_t batch = std::min<uint32_t>(N - dispatched, free0);
                cmds << _domain0_shader(
                            _ext_scratch_indices, _ring_slots, _tails,
                            make_uint4(0u, 0u, dispatched, batch),
                            make_uint4(dispatch_size.x, dispatch_size.y, dispatch_size.z, 1u),
                            args...)
                            .dispatch(batch);
                dispatched += batch;
                entry_dispatched += batch;
                ++continuation_dispatch_seq;
                ++async_consumer_dispatch_seq;
                notify_active_async_handlers(false);
                tails_dirty = true;
                continue;
            }

            // 3. Flush deferred queues (e.g. OOC/VT miss handlers) once non-deferred work
            //    and entry batches have coalesced.
            if (step_queue(true)) { continue; }

            // 4. Wait for one in-flight async batch to complete.
            if (poll_async(true)) { continue; }

            LUISA_ERROR_WITH_LOCATION(
                "FusedCoroScheduler stalled at iteration {} (dispatched={}/{}, queued={}, async={}).",
                iteration, dispatched, N, total_active_queued, in_flight_async.size());
        }

        _last_dispatch_stats.iteration_count = iteration;
        _last_dispatch_stats.entry_dispatched = entry_dispatched;
        _last_dispatch_stats.cut_spills = cut_spills;
        _last_dispatch_stats.resumed_count = resumed_count;
        _last_dispatch_stats.extension_count = extension_count;
        if (report_stats) {
            _last_dispatch_stats.elapsed_ms = dispatch_clock.toc();
        }
    }

public:
    FusedCoroScheduler(Device &device, const Coro &coro, const Config &config) noexcept
        : _config{config}, _device{&device} {
        LUISA_ASSERT(_config.thread_count != 0u,
                     "FusedCoroScheduler frame capacity must be positive.");
        LUISA_ASSERT(_config.execution_block_size >= 32u &&
                         _config.execution_block_size <= 1024u &&
                         _config.execution_block_size % 32u == 0u,
                     "FusedCoroScheduler execution block size must be a multiple of 32 in [32, 1024].");

        const auto *disable_packed_env = std::getenv("LUISA_CORO_DISABLE_PACKED_SOA");
        const bool disable_packed =
            disable_packed_env != nullptr &&
            disable_packed_env[0] == '1' && disable_packed_env[1] == '\0';
        _plan = detail::build_fused_coro_plan(
            coro.graph(), coro.frame(), _config, disable_packed);

        const size_t total_subs = coro.subroutine_count();
        _subroutines.reserve(total_subs);
        _trigger_tokens.reserve(total_subs);
        for (size_t i = 0u; i < total_subs; ++i) {
            _subroutines.emplace_back(coro[i]);
            _trigger_tokens.emplace_back(coro.trigger_token(i));
        }

        if (_plan.has_extensions) {
            _boundaries.reserve(coro.graph().boundary_count());
            for (const auto &src : coro.graph().boundaries()) {
                auto &dst = _boundaries.emplace_back(CoroGraph::Boundary{
                    .index = src.index,
                    .from_index = src.from_index,
                    .to_index = src.to_index,
                    .token = src.token,
                    .bindings = src.bindings,
                    .source_store = src.source_store,
                    .target_live = src.target_live,
                    .stages = src.stages});
                for (const auto &ext : src.extensions) {
                    dst.extensions.emplace_back(ext->clone());
                }
            }
            _ext_stages.reserve(_plan.ext_stages.size());
            for (const auto &sp : _plan.ext_stages) {
                const auto &b = _boundaries[sp.boundary_index];
                _ext_stages.emplace_back(RegisteredExtStage{
                    .stage = WavefrontCoroExtensionStage{
                        .queue_index = sp.queue_id,
                        .boundary = &b,
                        .extension = b.extensions[sp.stage_index_in_boundary].get(),
                        .dataflow = &b.stages[sp.stage_index_in_boundary]},
                    .domain_id = sp.domain_id,
                    .depth = sp.depth,
                    .queue_id = sp.queue_id,
                    .is_self_loop = (b.from_index == b.to_index)});
            }
        } else {
            _compile_zero_cut_shader();
        }
    }

    FusedCoroScheduler(Device &device, const Coro &coro) noexcept
        : FusedCoroScheduler{device, coro, Config{}} {}

    ~FusedCoroScheduler() noexcept override = default;

    template<typename Prepare>
    void register_extension_handler(Stream &stream, Prepare &&prepare) noexcept {
        LUISA_ASSERT(!_has_dispatched,
                     "FusedCoroScheduler extension handlers must be registered before dispatch.");
        if (!_plan.has_extensions) { return; }
        LUISA_ASSERT(!_finalized,
                     "FusedCoroScheduler extension handlers must be registered before finalize/dispatch.");
        auto &&prepare_facade = prepare;
        for (auto &reg : _ext_stages) {
            if (reg.handler != nullptr) { continue; }
            const auto &dom = _plan.domains[reg.domain_id];
            auto ctx = WavefrontCoroExtensionPrepareContext{
                .device = *_device,
                .stream = stream,
                .frame_desc = dom.frame_desc,
                .frame_layout = dom.layout,
                .frame_capacity = dom.capacity,
                .global_memory_soa = _config.global_memory_soa,
                .shader_option = _config.shader_option};
            luisa::unique_ptr<ExtensionHandler> handler{
                prepare_facade(ctx, std::as_const(reg.stage))};
            if (handler == nullptr) { continue; }
            LUISA_ASSERT(!handler->name().empty(),
                         "FusedCoroScheduler extension handler name must be non-empty.");
            reg.handler = std::move(handler);
        }
    }

    void finalize() noexcept override { _finalize_handlers_and_compile(); }

    [[nodiscard]] const Config &config() const noexcept { return _config; }
    [[nodiscard]] bool uses_cut_runtime() const noexcept { return _uses_cut_runtime; }
    [[nodiscard]] size_t compiled_shader_count() const noexcept {
        return _shader_structure_hashes.size();
    }
    [[nodiscard]] luisa::span<const uint64_t> shader_structure_hashes() const noexcept {
        return _shader_structure_hashes;
    }
    [[nodiscard]] size_t shared_spill_tail_group_count() const noexcept {
        return _shared_spill_tail_group_count;
    }
    [[nodiscard]] size_t shared_spill_tail_edge_count() const noexcept {
        return _shared_spill_tail_edge_count;
    }
    [[nodiscard]] size_t shared_spill_tail_saved_edges() const noexcept {
        return _shared_spill_tail_saved_edges;
    }
    [[nodiscard]] const FusedCoroDispatchStats &last_dispatch_stats() const noexcept {
        return _last_dispatch_stats;
    }
    /// Pre-allocation host quote from a recorded coroutine layout (zero GPU
    /// allocations, zero shader compilations). Uses the exact same
    /// `FusedCoroPlan` + `build_fused_coro_buffer_spec` as runtime allocation.
    [[nodiscard]] static CoroSchedulerDeviceMemoryUsage quote_device_memory(
        const CoroGraph &graph,
        const CoroFrameDesc &root_frame,
        const Config &config = Config{},
        bool assume_extensions_active = true,
        bool assume_filtered_advance = true,
        bool assume_blocking_async = false) noexcept {
        const auto *disable_packed_env = std::getenv("LUISA_CORO_DISABLE_PACKED_SOA");
        const bool disable_packed =
            disable_packed_env != nullptr &&
            disable_packed_env[0] == '1' && disable_packed_env[1] == '\0';
        const auto plan = detail::build_fused_coro_plan(
            graph, root_frame, config, disable_packed);
        if (!plan.has_extensions || !assume_extensions_active) { return {}; }
        const size_t G = plan.domains.size();
        luisa::vector<uint8_t> domain_has_cut(G, 0u);
        const uint global_async_slots = _effective_async_max_slots(config, true);
        luisa::vector<luisa::string> adom_names;
        luisa::vector<uint> adom_caps;
        luisa::vector<detail::CoroAsyncTransientStageInfo> async_stages;
        for (size_t si = 0u; si < plan.ext_stages.size(); ++si) {
            const auto &sp = plan.ext_stages[si];
            if (sp.domain_id < G) { domain_has_cut[sp.domain_id] = 1u; }
            const auto &b = graph.boundary(sp.boundary_index);
            const auto &st = b.stages[sp.stage_index_in_boundary];
            const bool is_async = assume_blocking_async || st.is_blocking_async();
            if (is_async && sp.domain_id < G) {
                luisa::string name = !st.async_domain.empty() ?
                                         st.async_domain :
                                         luisa::format("__fused_stage_{}", si);
                auto it = std::find(adom_names.begin(), adom_names.end(), name);
                size_t adom = 0u;
                if (it == adom_names.end()) {
                    adom = adom_names.size();
                    adom_names.emplace_back(std::move(name));
                    adom_caps.emplace_back(std::max<uint>(1u, global_async_slots));
                } else {
                    adom = static_cast<size_t>(it - adom_names.begin());
                }
                async_stages.push_back(detail::CoroAsyncTransientStageInfo{
                    .frame_domain_id = sp.domain_id,
                    .domain_buffer_bytes =
                        static_cast<uint64_t>(plan.domains[sp.domain_id].capacity) *
                        sizeof(uint),
                    .async_domain_index = adom});
            }
        }
        const auto active_info = detail::fused_plan_active_domains(plan, domain_has_cut);
        const bool has_cut = std::any_of(
            active_info.domain_active.begin(), active_info.domain_active.end(),
            [](uint8_t v) noexcept { return v != 0u; });
        return detail::build_fused_coro_buffer_spec(
                   plan, active_info.domain_active, has_cut, assume_filtered_advance,
                   async_stages, adom_caps, global_async_slots)
            .usage;
    }
    [[nodiscard]] static CoroSchedulerDeviceMemoryUsage quote_device_memory(
        const Coro &coro,
        const Config &config = Config{},
        bool assume_extensions_active = true,
        bool assume_filtered_advance = true,
        bool assume_blocking_async = false) noexcept {
        return quote_device_memory(
            coro.graph(), coro.frame(), config,
            assume_extensions_active, assume_filtered_advance, assume_blocking_async);
    }
    [[nodiscard]] CoroSchedulerDeviceMemoryUsage
    planned_device_memory_usage() const noexcept override {
        if (_finalized) { return device_memory_usage(); }
        if (!_plan.has_extensions) { return {}; }
        const size_t G = _plan.domains.size();
        const uint global_async_slots = _effective_async_max_slots(_config, true);
        luisa::vector<uint8_t> domain_has_cut(G, 0u);
        bool any_active_handler = false;
        bool any_filtered = false;
        luisa::vector<luisa::string> adom_names;
        luisa::vector<uint> adom_caps;
        luisa::vector<detail::CoroAsyncTransientStageInfo> async_stages;
        for (size_t si = 0u; si < _ext_stages.size(); ++si) {
            const auto &reg = _ext_stages[si];
            if (reg.handler == nullptr) { continue; }
            any_active_handler = true;
            if (reg.domain_id < G) { domain_has_cut[reg.domain_id] = 1u; }
            const auto exec = reg.handler->execution();
            if (exec != WavefrontCoroExtensionExecution::before_resume &&
                reg.handler->supports_filtered_advance()) {
                any_filtered = true;
            }
            if (exec == WavefrontCoroExtensionExecution::blocking_async &&
                reg.domain_id < G) {
                luisa::string domain_name;
                if (!reg.handler->async_domain().empty()) {
                    domain_name = luisa::string{reg.handler->async_domain()};
                } else if (reg.stage.dataflow != nullptr &&
                           !reg.stage.dataflow->async_domain.empty()) {
                    domain_name = reg.stage.dataflow->async_domain;
                } else {
                    domain_name = luisa::format("__fused_stage_{}", si);
                }
                auto it = std::find(adom_names.begin(), adom_names.end(), domain_name);
                size_t adom = 0u;
                if (it == adom_names.end()) {
                    adom = adom_names.size();
                    adom_names.emplace_back(std::move(domain_name));
                    adom_caps.emplace_back(std::max<uint>(1u, global_async_slots));
                } else {
                    adom = static_cast<size_t>(it - adom_names.begin());
                }
                const uint hmax = std::max<uint>(1u, reg.handler->max_async_in_flight_batches());
                adom_caps[adom] = std::min(adom_caps[adom], hmax);
                async_stages.push_back(detail::CoroAsyncTransientStageInfo{
                    .frame_domain_id = reg.domain_id,
                    .domain_buffer_bytes =
                        static_cast<uint64_t>(_plan.domains[reg.domain_id].capacity) *
                        sizeof(uint),
                    .async_domain_index = adom});
            }
        }
        if (!any_active_handler) { return {}; }
        const auto active_info = detail::fused_plan_active_domains(_plan, domain_has_cut);
        return detail::build_fused_coro_buffer_spec(
                   _plan, active_info.domain_active, true, any_filtered,
                   async_stages, adom_caps, global_async_slots)
            .usage;
    }
    [[nodiscard]] CoroSchedulerDeviceMemoryUsage
    device_memory_usage() const noexcept override {
        CoroSchedulerDeviceMemoryUsage mem{};
        for (const auto &buf : _frame_buffers) {
            mem.frame_bytes = detail::coro_saturating_add(
                mem.frame_bytes, detail::coro_buffer_device_bytes(buf));
        }
        const auto add_other = [&](uint64_t bytes) noexcept {
            mem.other_resident_bytes = detail::coro_saturating_add(
                mem.other_resident_bytes, bytes);
        };
        add_other(detail::coro_buffer_device_bytes(_ring_slots));
        add_other(detail::coro_buffer_device_bytes(_tails));
        add_other(detail::coro_buffer_device_bytes(_join_counters));
        add_other(detail::coro_buffer_device_bytes(_ext_scratch_indices));
        add_other(detail::coro_buffer_device_bytes(_admit_child_heads));
        add_other(detail::coro_buffer_device_bytes(_advance_ready_flags));
        if (_uses_cut_runtime && _global_async_max_slots > 0u) {
            luisa::vector<detail::CoroAsyncTransientStageInfo> stages;
            for (const auto &reg : _ext_stages) {
                if (reg.handler != nullptr && reg.is_blocking_async &&
                    reg.domain_id < _plan.domains.size()) {
                    stages.push_back(detail::CoroAsyncTransientStageInfo{
                        .frame_domain_id = reg.domain_id,
                        .domain_buffer_bytes =
                            static_cast<uint64_t>(_plan.domains[reg.domain_id].capacity) *
                            sizeof(uint),
                        .async_domain_index = reg.async_domain_index});
                }
            }
            mem.dispatch_transient_peak_bytes =
                detail::coro_compute_async_transient_peak_bytes(
                    stages, _domain_max_async_slots, _global_async_max_slots);
        }
        return mem;
    }
    [[nodiscard]] const CoroFrameStorageLayout &domain_frame_layout(
        size_t domain_id = 0u) const noexcept {
        LUISA_ASSERT(domain_id < _plan.domains.size(),
                     "FusedCoroScheduler has no frame domain {}.", domain_id);
        return _plan.domains[domain_id].layout;
    }
};

template<typename... Args>
FusedCoroScheduler(Device &, const Coroutine<void(Args...)> &)
    -> FusedCoroScheduler<Args...>;

template<typename... Args>
FusedCoroScheduler(Device &, const Coroutine<void(Args...)> &,
                   const FusedCoroSchedulerConfig &)
    -> FusedCoroScheduler<Args...>;

}// namespace luisa::compute::coro
