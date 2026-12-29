//
// Multi-domain Wavefront scheduler engine for structured static $spawn / $job coroutines.
//

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <utility>

#include <luisa/core/logging.h>
#include <luisa/core/stl/algorithm.h>
#include <luisa/core/stl/format.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/coro/coro_frame_storage.h>
#include <luisa/coro/coro_graph.h>
#include <luisa/coro/coro_scheduler.h>
#include <luisa/coro/schedulers/wavefront_extension.h>
#include <luisa/coro/schedulers/wavefront_extension_batch.h>
#include <luisa/dsl/coro_frame.h>
#include <luisa/dsl/coro_func.h>
#include <luisa/dsl/stmt.h>
#include <luisa/dsl/syntax.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/byte_buffer.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/shader.h>
#include <luisa/runtime/stream.h>

namespace luisa::compute::coro::detail {

template<typename... Args>
class WavefrontSpawnScheduler {

public:
    using Coro = Coroutine<void(Args...)>;
    using Config = WavefrontCoroSchedulerConfig;
    using ExtensionHandler = WavefrontCoroSchedulerExtensionHandler;
    using ExtensionStage = WavefrontCoroExtensionStage;
    using DispatchStats = WavefrontCoroDispatchStats;
    using ShaderInfo = WavefrontCoroShaderInfo;

    static constexpr uint32_t kInvalidQueue = std::numeric_limits<uint32_t>::max();

private:
    struct DomainInfo {
        uint32_t capacity{0u};
        uint32_t depth{0u};
        size_t parent_domain_id{0u};
        size_t entry_node_index{0u};
        luisa::optional<size_t> parent_slot_field;
        const CoroGraph::SpawnJobGroup *owner_jg{nullptr};
        const CoroGraph::JoinEdge *owner_je{nullptr};
        const CoroGraph::SpawnEdge *owner_se{nullptr};
        size_t owner_spawn_edge_idx{0u};
        std::array<bool, CoroFrameDesc::reserved_field_count> needed_reserved{};
        luisa::vector<uint8_t> omitted_field_flags;
        CoroFrameStorageLayout layout;
        CoroFrameIOPlan io_plan;
        ByteBuffer frame_buffer;
        uint32_t free_queue_id{kInvalidQueue};
        luisa::vector<size_t> ancestor_chain;
    };

    struct QueueInfo {
        enum class Kind : uint8_t {
            free_pool,
            node,
            spawner,
            extension,
        };
        Kind kind{Kind::node};
        uint32_t domain_id{0u};
        uint32_t depth{0u};
        uint32_t capacity{0u};
        uint32_t ring_base{0u};
        uint32_t ring_cap{0u};
        uint32_t tail_index{0u};
        size_t owner_index{0u};
    };

    struct ResolvedField {
        size_t domain_id{0u};
        size_t field_index{0u};
        luisa::vector<size_t> hop_domains;
    };

    struct SpawnSiteInfo {
        size_t site_index{0u};
        uint32_t parent_domain_id{0u};
        uint32_t depth{0u};
        size_t from_node_index{0u};
        size_t after_spawn_node_index{0u};
        luisa::optional<size_t> stolen_entry_node_index;
        luisa::optional<size_t> join_wait_node_index;
        uint32_t spawn_token{0u};
        uint32_t join_token{0u};
        bool is_joined{true};
        bool has_stolen_job{false};
        bool needs_join_counter{false};
        uint32_t spawner_queue_id{kInvalidQueue};
        uint32_t join_counter_offset{0u};
        uint32_t initial_join_count{0u};
        luisa::vector<uint32_t> child_domains;
        luisa::vector<size_t> sibling_wb_parent_fields;
        luisa::vector<size_t> join_edge_indices;
        Shader1D<Buffer<uint>, Buffer<uint>, Buffer<uint>, Buffer<uint>, uint, uint> admit_shader;
    };

    struct NodeMeta {
        uint32_t queue_id{kInvalidQueue};
        uint32_t domain_id{0u};
        uint32_t block_size{256u};
        bool is_runnable{false};
    };

    struct ExtensionRoute {
        uint32_t token{0u};
        uint32_t boundary_index{0u};
        luisa::vector<size_t> source_store_fields;
    };

    struct RegisteredExtStage {
        WavefrontCoroExtensionStage stage;
        luisa::unique_ptr<ExtensionHandler> handler;
        uint32_t domain_id{0u};
        uint32_t depth{0u};
        uint32_t queue_id{kInvalidQueue};
        uint32_t next_queue_id{kInvalidQueue};
        WavefrontCoroExtensionExecution execution{WavefrontCoroExtensionExecution::stage};
        bool is_blocking_async{false};
        luisa::vector<size_t> before_resume_chain;
    };

    struct AsyncInFlightBatch {
        size_t stage_idx{0u};
        uint32_t frame_count{0u};
        WavefrontCoroAsyncBatchTicket ticket{};
        Buffer<uint> indices_buffer;
    };

private:
    Config _config;
    Device *_device{nullptr};
    luisa::vector<CoroFrameDesc> _domain_frame_descs;
    luisa::vector<DomainInfo> _domains;
    luisa::vector<QueueInfo> _queues;
    luisa::vector<SpawnSiteInfo> _spawn_sites;
    luisa::vector<NodeMeta> _nodes;
    luisa::vector<luisa::vector<size_t>> _node_targets;
    luisa::vector<bool> _node_is_terminal;
    uint32_t _max_depth{0u};
    uint32_t _active_root_capacity{0u};
    uint32_t _total_join_counter_slots{0u};
    uint32_t _max_domain_capacity{0u};
    uint32_t _max_jobs_per_site{0u};

    luisa::vector<CoroGraph::Boundary> _extension_boundaries;
    luisa::vector<size_t> _extension_boundary_domains;
    luisa::vector<RegisteredExtStage> _extension_stages;
    luisa::vector<luisa::vector<ExtensionRoute>> _extension_routes;
    luisa::vector<uint32_t> _extension_route_table;
    bool _extension_handlers_finalized{false};

    Buffer<uint> _ring_slots_buffer;
    Buffer<uint> _tails_buffer;
    Buffer<uint> _spawn_join_counters;
    Buffer<uint> _extension_route_buffer;
    Buffer<uint> _ext_scratch_indices;
    Buffer<uint> _advance_ready_flags;
    Buffer<uint> _admit_child_heads_buffer;

    Shader1D<Buffer<uint>, Buffer<uint>> _init_shader;
    Shader1D<Buffer<uint>, Buffer<uint>, uint4> _unwrap_ring_shader;
    Shader1D<Buffer<uint>, Buffer<uint>, Buffer<uint>, uint4> _enqueue_contiguous_shader;
    Shader1D<Buffer<uint>, Buffer<uint>, Buffer<uint>, Buffer<uint>, uint4, uint4>
        _enqueue_filtered_shader;
    Shader1D<Buffer<uint>, Buffer<uint>, uint4, uint, uint, uint3, Args...> _gen_kernel;
    luisa::vector<Shader1D<Buffer<uint>, Buffer<uint>, Buffer<uint>, uint4, Args...>>
        _resume_kernels;

    luisa::vector<uint64_t> _shader_structure_hashes;
    luisa::vector<ShaderInfo> _shader_infos;
    DispatchStats _last_dispatch_stats;

private:
    [[nodiscard]] static bool _parse_bool_env(const char *name, bool default_val) noexcept {
        if (const auto *raw = std::getenv(name)) {
            if (raw[0] == '0' && raw[1] == '\0') { return false; }
            if (raw[0] == '1' && raw[1] == '\0') { return true; }
        }
        return default_val;
    }

    static void _append_unique(luisa::vector<size_t> &vec, size_t v) noexcept {
        if (std::find(vec.begin(), vec.end(), v) == vec.end()) {
            vec.emplace_back(v);
        }
    }

    [[nodiscard]] static luisa::vector<size_t> _strip_reserved_fields(
        luisa::span<const size_t> fields,
        luisa::span<const size_t> exclude = {}) noexcept {
        luisa::vector<size_t> out;
        out.reserve(fields.size());
        for (size_t f : fields) {
            if (f < CoroFrameDesc::reserved_field_count) { continue; }
            if (std::find(exclude.begin(), exclude.end(), f) != exclude.end()) { continue; }
            _append_unique(out, f);
        }
        luisa::sort(out.begin(), out.end());
        return out;
    }

    [[nodiscard]] luisa::vector<size_t> _filter_local_store_fields(
        size_t dom_id,
        luisa::span<const size_t> fields,
        luisa::span<const size_t> exclude = {}) const noexcept {
        luisa::vector<size_t> out;
        out.reserve(fields.size());
        for (size_t f : fields) {
            if (f < CoroFrameDesc::reserved_field_count) { continue; }
            if (_is_field_omitted(dom_id, f)) { continue; }
            if (std::find(exclude.begin(), exclude.end(), f) != exclude.end()) { continue; }
            _append_unique(out, f);
        }
        luisa::sort(out.begin(), out.end());
        return out;
    }

    [[nodiscard]] static auto _dispatch_id_from_linear_index(
        UInt global_index, UInt3 dispatch_shape) noexcept {
        auto index_z = global_index / (dispatch_shape.x * dispatch_shape.y);
        auto index_xy = global_index - index_z * dispatch_shape.x * dispatch_shape.y;
        auto index_y = index_xy / dispatch_shape.x;
        auto index_x = index_xy - index_y * dispatch_shape.x;
        return make_uint3(index_x, index_y, index_z);
    }

    template<typename S, typename K>
    void _compile_shader(S &slot, K &&kernel, luisa::string_view stage_key,
                         luisa::string_view label, uint max_registers = 0u) noexcept {
        auto opt = coro_scheduler_shader_option(_config.shader_option, stage_key);
        if (max_registers != 0u) {
            LUISA_ASSERT(max_registers <= 255u, "Invalid register limit for '{}'.", label);
            opt.max_registers = max_registers;
        }
        if (kernel.function()->name().empty()) {
            kernel.function()->set_name(stage_key);
        }
        _shader_structure_hashes.emplace_back(kernel.function()->hash());
        _shader_infos.emplace_back(ShaderInfo{
            .stage = luisa::string{label},
            .structural_hash = _shader_structure_hashes.back()});
        slot = coro_scheduler_label_shader(
            _device->compile(kernel, std::move(opt)), _shader_infos.back().stage);
    }

    [[nodiscard]] bool _is_field_omitted(size_t dom_id, size_t field_index) const noexcept {
        const auto &dom = _domains[dom_id];
        if (!_config.global_memory_soa) { return false; }
        return dom.layout.is_field_omitted(field_index) ||
               dom.layout.field_strides[field_index] == 0u;
    }

    [[nodiscard]] ResolvedField _resolve_physical_field(
        size_t dom_id, size_t field_index) const noexcept {
        ResolvedField res;
        size_t cur_d = dom_id;
        size_t cur_f = field_index;
        while (_is_field_omitted(cur_d, cur_f)) {
            const auto *jg = _domains[cur_d].owner_jg;
            LUISA_ASSERT(jg != nullptr && _domains[cur_d].parent_slot_field.has_value(),
                         "Omitted coroutine field {} in domain {} has no joined parent mapping.",
                         cur_f, cur_d);
            bool found = false;
            for (const auto &m : jg->shared_read_mappings) {
                if (m.child_field_index == cur_f) {
                    res.hop_domains.emplace_back(cur_d);
                    cur_f = m.parent_field_index;
                    cur_d = _domains[cur_d].parent_domain_id;
                    found = true;
                    break;
                }
            }
            LUISA_ASSERT(found,
                         "Field {} omitted from domain {} layout was not found in shared_read_mappings.",
                         cur_f, cur_d);
        }
        res.domain_id = cur_d;
        res.field_index = cur_f;
        return res;
    }

    [[nodiscard]] static const Expression *_read_physical_field_expr(
        const Expr<ByteBuffer> &buffer,
        const Expr<uint> &frame_index,
        const Expr<uint> &capacity,
        const CoroFrameDesc &desc,
        const CoroFrameStorageLayout &layout,
        bool soa,
        size_t field_index,
        bool is_volatile = false) noexcept {
        auto *fb = luisa::compute::detail::FunctionBuilder::current();
        const Type *type = desc.frame_field_type(field_index);
        UInt offset = def(0u);
        if (soa) {
            LUISA_ASSERT(layout.field_strides[field_index] != 0u,
                         "Reading unallocated coroutine frame field {}.", field_index);
            offset = coro_frame_runtime_soa_offset(frame_index, capacity, layout, field_index);
        } else {
            offset = static_cast<uint>(layout.field_offsets[field_index]) +
                     frame_index * static_cast<uint>(layout.frame_stride);
        }
        coro_frame_mark_raw_access(layout);
        return fb->call(
            type,
            is_volatile ? CallOp::BYTE_BUFFER_VOLATILE_READ : CallOp::BYTE_BUFFER_READ,
            {buffer.expression(), luisa::compute::detail::extract_expression(offset)});
    }

    static void _write_physical_field_expr(
        const Expr<ByteBuffer> &buffer,
        const Expr<uint> &frame_index,
        const Expr<uint> &capacity,
        const CoroFrameStorageLayout &layout,
        bool soa,
        size_t field_index,
        const Expression *value_expr,
        bool is_volatile = false) noexcept {
        auto *fb = luisa::compute::detail::FunctionBuilder::current();
        UInt offset = def(0u);
        if (soa) {
            LUISA_ASSERT(layout.field_strides[field_index] != 0u,
                         "Writing unallocated coroutine frame field {}.", field_index);
            offset = coro_frame_runtime_soa_offset(frame_index, capacity, layout, field_index);
        } else {
            offset = static_cast<uint>(layout.field_offsets[field_index]) +
                     frame_index * static_cast<uint>(layout.frame_stride);
        }
        coro_frame_mark_raw_access(layout);
        fb->call(
            is_volatile ? CallOp::BYTE_BUFFER_VOLATILE_WRITE : CallOp::BYTE_BUFFER_WRITE,
            {buffer.expression(), luisa::compute::detail::extract_expression(offset), value_expr});
    }

    static void _emit_enqueue(
        const Expr<Buffer<uint>> &rings,
        const Expr<Buffer<uint>> &tails,
        const QueueInfo &q,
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
            const size_t target_anc = _domains[hd].parent_domain_id;
            auto [it, inserted] = cached_slots.try_emplace(target_anc, def(0u));
            if (inserted) {
                const auto &hd_dom = _domains[hd];
                const auto &hd_desc = _domain_frame_descs[hd];
                const size_t ps_field = *hd_dom.parent_slot_field;
                auto *expr = _read_physical_field_expr(
                    buf_exprs.at(hd), cur, hd_dom.capacity, hd_desc,
                    hd_dom.layout, _config.global_memory_soa, ps_field);
                it->second = Expr<uint>{expr};
            }
            cur = it->second;
        }
        return cur;
    }

    void _emit_route_transition(
        const Coro &coro,
        size_t dom_id,
        size_t node_idx,
        CoroFrame &frame,
        const UInt &slot,
        const luisa::unordered_map<size_t, Expr<ByteBuffer>> &dom_bufs,
        const Expr<Buffer<uint>> &rings,
        const Expr<Buffer<uint>> &tails,
        const Expr<Buffer<uint>> &join_counters,
        const luisa::optional<Expr<Buffer<uint>>> &ext_route_table) const noexcept {
        const auto &dom = _domains[dom_id];
        const auto &desc = _domain_frame_descs[dom_id];
        const bool soa = _config.global_memory_soa;
        const auto &dom_buf = dom_bufs.at(dom_id);
        const auto &free_q = _queues[dom.free_queue_id];

        auto raw_next = def(frame.target_token);
        auto handled = def(false);

        // 1. Termination frees the slot back to its owning domain's free pool.
        dsl::if_(frame.is_terminated(), [&] {
            _emit_enqueue(rings, tails, free_q, slot);
            handled = true;
        });

        // 2. Joined child exit: copy disjoint writebacks directly into parent buffer,
        //    free child slot, decrement parent's spawn join counter, and wake after_spawn if last.
        if (dom_id > 0u && dom.owner_je != nullptr &&
            std::find(_node_targets[node_idx].begin(), _node_targets[node_idx].end(),
                      dom.owner_je->child_exit_node_index) != _node_targets[node_idx].end()) {
            const auto &je = *dom.owner_je;
            const auto &pdom = _domains[je.parent_domain_id];
            const auto &pdesc = _domain_frame_descs[je.parent_domain_id];
            const auto &pbuf = dom_bufs.at(je.parent_domain_id);
            const auto &site = _spawn_sites[dom.owner_spawn_edge_idx];
            LUISA_ASSERT(site.needs_join_counter, "Joined child domain missing join counter.");
            const uint32_t exit_tok = static_cast<uint32_t>(je.child_exit_token);
            dsl::if_(!handled & (raw_next == exit_tok), [&] {
                auto *fb = luisa::compute::detail::FunctionBuilder::current();
                const size_t ps_field = *dom.parent_slot_field;
                auto *ps_expr = _read_physical_field_expr(
                    dom_buf, slot, dom.capacity, desc, dom.layout, soa, ps_field);
                UInt parent_slot = Expr<uint>{ps_expr};
                for (const auto &wb : je.writeback_mappings) {
                    const Type *wb_type = desc.frame_field_type(wb.child_field_index);
                    LUISA_ASSERT(wb_type == pdesc.frame_field_type(wb.parent_field_index),
                                 "JoinEdge writeback field type mismatch.");
                    const Expression *val_expr = fb->member(
                        wb_type, frame.expression(), wb.child_field_index);
                    _write_physical_field_expr(
                        pbuf, parent_slot, pdom.capacity, pdom.layout, soa,
                        wb.parent_field_index, val_expr);
                }
                _emit_enqueue(rings, tails, free_q, slot);
                auto old = join_counters.atomic(site.join_counter_offset + parent_slot).fetch_sub(1u);
                const auto &after_q = _queues[_nodes[je.after_spawn_node_index].queue_id];
                dsl::if_(old == 1u, [&] {
                    _emit_enqueue(rings, tails, after_q, parent_slot);
                });
                handled = true;
            });
        }

        // 3. $spawn site admission from this node: store live output/spawn fields and queue into spawner.
        for (const auto &site : _spawn_sites) {
            if (site.parent_domain_id != dom_id) {
                continue;
            }
            const size_t target_idx = site.has_stolen_job ?
                                          *site.stolen_entry_node_index :
                                          site.after_spawn_node_index;
            if (std::find(_node_targets[node_idx].begin(), _node_targets[node_idx].end(),
                          target_idx) == _node_targets[node_idx].end()) {
                continue;
            }
            auto store_fields = _filter_local_store_fields(
                dom_id, dom.io_plan.transition_output_fields[node_idx][target_idx]);
            const auto &spawner_q = _queues[site.spawner_queue_id];
            dsl::if_(!handled & (raw_next == site.spawn_token), [&] {
                if (!store_fields.empty()) {
                    coro_frame_store(
                        dom_buf, slot, dom.capacity, frame,
                        dom.layout, soa, luisa::span{store_fields},
                        false, false);
                }
                _emit_enqueue(rings, tails, spawner_q, slot);
                handled = true;
            });
        }

        // 4. Stolen job join: store outputs EXCLUDING sibling writeback parent fields,
        //    decrement join counter, and wake after_spawn iff old == 1.
        for (const auto &site : _spawn_sites) {
            if (site.parent_domain_id != dom_id || !site.has_stolen_job) {
                continue;
            }
            if (std::find(_node_targets[node_idx].begin(), _node_targets[node_idx].end(),
                          site.after_spawn_node_index) == _node_targets[node_idx].end()) {
                continue;
            }
            auto store_fields = _filter_local_store_fields(
                dom_id,
                dom.io_plan.transition_output_fields[node_idx][site.after_spawn_node_index],
                site.sibling_wb_parent_fields);
            const auto &after_q = _queues[_nodes[site.after_spawn_node_index].queue_id];
            dsl::if_(!handled & (raw_next == site.join_token), [&] {
                if (!store_fields.empty()) {
                    coro_frame_store(
                        dom_buf, slot, dom.capacity, frame,
                        dom.layout, soa, luisa::span{store_fields},
                        false, false);
                }
                auto old = join_counters.atomic(site.join_counter_offset + slot).fetch_sub(1u);
                dsl::if_(old == 1u, [&] {
                    _emit_enqueue(rings, tails, after_q, slot);
                });
                handled = true;
            });
        }

        // 5. User CoroSuspendExtension boundaries inside this node/domain.
        if (ext_route_table.has_value() && !_extension_routes[node_idx].empty()) {
            luisa::vector<uint32_t> dom_ext_queues;
            for (const auto &reg : _extension_stages) {
                if (reg.domain_id == dom_id) {
                    dom_ext_queues.emplace_back(reg.queue_id);
                }
            }
            for (const auto &route : _extension_routes[node_idx]) {
                auto store_fields = _filter_local_store_fields(dom_id, route.source_store_fields);
                dsl::if_(!handled & (raw_next == route.token), [&] {
                    auto stage_q = ext_route_table->read(route.boundary_index);
                    dsl::if_(stage_q != kInvalidQueue, [&] {
                        if (!store_fields.empty()) {
                            coro_frame_store(
                                dom_buf, slot, dom.capacity, frame,
                                dom.layout, soa, luisa::span{store_fields},
                                false, false);
                        }
                        if (dom_ext_queues.size() == 1u) {
                            _emit_enqueue(rings, tails, _queues[dom_ext_queues.front()], slot);
                        } else if (!dom_ext_queues.empty()) {
                            auto sw = dsl::switch_(stage_q);
                            for (uint32_t qid : dom_ext_queues) {
                                sw = std::move(sw).case_(qid, [&, qid] {
                                    _emit_enqueue(rings, tails, _queues[qid], slot);
                                });
                            }
                            std::move(sw).default_([] {});
                        }
                        handled = true;
                    });
                });
            }
        }

        // 6. Intra-domain continuation transitions.
        for (size_t target_ni : _node_targets[node_idx]) {
            if (target_ni >= _nodes.size() || !_nodes[target_ni].is_runnable ||
                _nodes[target_ni].domain_id != dom_id) {
                continue;
            }
            const uint32_t target_tok =
                static_cast<uint32_t>(coro.trigger_token(target_ni));
            // Do not hijack transitions handled by $spawn admit or stolen join.
            bool skip_as_spawn_or_join = false;
            for (const auto &site : _spawn_sites) {
                if (site.parent_domain_id != dom_id) { continue; }
                const size_t admit_target_idx = site.has_stolen_job ?
                                                    *site.stolen_entry_node_index :
                                                    site.after_spawn_node_index;
                if (target_ni == admit_target_idx && site.spawn_token == target_tok) {
                    skip_as_spawn_or_join = true;
                    break;
                }
                if (site.has_stolen_job && target_ni == site.after_spawn_node_index &&
                    site.join_token == target_tok) {
                    skip_as_spawn_or_join = true;
                    break;
                }
            }
            if (skip_as_spawn_or_join) { continue; }

            auto store_fields = _filter_local_store_fields(
                dom_id, dom.io_plan.transition_output_fields[node_idx][target_ni]);
            const auto &target_q = _queues[_nodes[target_ni].queue_id];
            dsl::if_(!handled & (raw_next == target_tok), [&] {
                if (!store_fields.empty()) {
                    coro_frame_store(
                        dom_buf, slot, dom.capacity, frame,
                        dom.layout, soa, luisa::span{store_fields},
                        false, false);
                }
                _emit_enqueue(rings, tails, target_q, slot);
                handled = true;
            });
        }
    }

    [[nodiscard]] QueueInfo &_add_queue(
        QueueInfo::Kind kind, uint32_t dom_id, size_t owner_index,
        uint32_t &ring_cursor) noexcept {
        const auto &dom = _domains[dom_id];
        const uint32_t cap = dom.capacity;
        const uint32_t rcap = 2u * cap;
        const uint32_t qid = static_cast<uint32_t>(_queues.size());
        auto &q = _queues.emplace_back(QueueInfo{
            .kind = kind,
            .domain_id = dom_id,
            .depth = dom.depth,
            .capacity = cap,
            .ring_base = ring_cursor,
            .ring_cap = rcap,
            .tail_index = qid,
            .owner_index = owner_index});
        LUISA_ASSERT(ring_cursor <= std::numeric_limits<uint32_t>::max() - rcap,
                     "Wavefront spawn ring buffer capacity overflow.");
        ring_cursor += rcap;
        return q;
    }

    void _prepare_domains_and_queues(const Coro &coro) noexcept {
        const auto &graph = coro.graph();
        const size_t G = graph.frame_domain_count();
        const size_t nc = coro.subroutine_count();
        LUISA_ASSERT(G >= 2u, "WavefrontSpawnScheduler requires at least one child domain or spawn edge.");

        _domain_frame_descs.resize(G);
        _domains.resize(G);
        for (size_t d = 0u; d < G; ++d) {
            const auto &fd = graph.frame_domain(d);
            _domain_frame_descs[d] = (d == 0u) ? coro.frame() : fd.frame_desc;
            _domains[d].depth = static_cast<uint32_t>(fd.depth);
            _domains[d].entry_node_index = fd.entry_node_index;
            _domains[d].parent_slot_field = fd.parent_slot_field;
            _domains[d].capacity = (d == 0u) ?
                                       _config.thread_count :
                                       (_config.child_frame_capacity != 0u ?
                                            _config.child_frame_capacity :
                                            _config.thread_count);
            LUISA_ASSERT(_domains[d].capacity != 0u,
                         "Wavefront domain {} capacity must be positive.", d);
            _max_depth = std::max(_max_depth, _domains[d].depth);
            _max_domain_capacity = std::max(_max_domain_capacity, _domains[d].capacity);
        }
        _active_root_capacity = _domains[0].capacity;
        LUISA_ASSERT(_active_root_capacity != 0u,
                     "Wavefront root active frame capacity must be positive.");

        for (size_t se_i = 0u; se_i < graph.spawn_edge_count(); ++se_i) {
            const auto &se = graph.spawn_edge(se_i);
            _max_jobs_per_site = std::max(_max_jobs_per_site, static_cast<uint32_t>(se.jobs.size()));
            for (const auto &jg : se.jobs) {
                auto &cdom = _domains[jg.child_domain_id];
                cdom.parent_domain_id = se.parent_domain_id;
                cdom.owner_jg = &jg;
                cdom.owner_se = &se;
                cdom.owner_spawn_edge_idx = se_i;
            }
        }
        for (size_t je_i = 0u; je_i < graph.join_edge_count(); ++je_i) {
            const auto &je = graph.join_edge(je_i);
            _domains[je.child_domain_id].owner_je = &je;
        }
        for (size_t d = 0u; d < G; ++d) {
            size_t cur = d;
            while (cur > 0u) {
                _domains[d].ancestor_chain.emplace_back(cur);
                cur = _domains[cur].parent_domain_id;
            }
            _domains[d].ancestor_chain.emplace_back(0u);
        }

        // Collect user extension boundaries (preserving descriptors independently of `coro`).
        if (std::any_of(graph.boundaries().begin(), graph.boundaries().end(),
                        [](const auto &b) noexcept { return !b.extensions.empty(); })) {
            _extension_boundaries.reserve(graph.boundary_count());
            _extension_boundary_domains.reserve(graph.boundary_count());
            for (const auto &source : graph.boundaries()) {
                const size_t b_dom = graph.node(source.from_index).domain_id;
                _extension_boundary_domains.emplace_back(b_dom);
                auto &boundary = _extension_boundaries.emplace_back(CoroGraph::Boundary{
                    .index = source.index,
                    .from_index = source.from_index,
                    .to_index = source.to_index,
                    .token = source.token,
                    .bindings = source.bindings,
                    .source_store = source.source_store,
                    .target_live = source.target_live,
                    .stages = source.stages});
                for (const auto &ext : source.extensions) {
                    boundary.extensions.emplace_back(ext == nullptr ? nullptr : ext->clone());
                }
            }
        }

        // Collect per-domain extension-bound fields (not dormant source_store/target_live)
        // so extension handlers in child domains stay local without defeating shared_read omission.
        luisa::vector<luisa::vector<size_t>> boundary_fields_per_domain(G);
        for (size_t bi = 0u; bi < _extension_boundaries.size(); ++bi) {
            const auto &b = _extension_boundaries[bi];
            const size_t d = _extension_boundary_domains[bi];
            auto &bf = boundary_fields_per_domain[d];
            for (const auto &acc : b.bindings) {
                for (const auto &p : acc.pieces()) { _append_unique(bf, p.field_index); }
            }
            for (const auto &st : b.stages) {
                for (size_t f : st.use.slots) { _append_unique(bf, f); }
                for (size_t f : st.def.slots) { _append_unique(bf, f); }
                for (size_t f : st.reconstruct_slots) { _append_unique(bf, f); }
                for (size_t f : st.required_def.slots) { _append_unique(bf, f); }
                for (size_t f : st.rmw_slots) { _append_unique(bf, f); }
            }
        }

        // Compute per-domain IO plans and reserved identity requirements bottom-up.
        for (size_t d = 0u; d < G; ++d) {
            _domains[d].io_plan = coro_frame_make_io_plan(
                graph, _domain_frame_descs[d].frame_field_count(),
                {.externalize_target_token = false}, d);
            for (size_t r = 0u; r < CoroFrameDesc::reserved_field_count; ++r) {
                for (size_t ni = 0u; ni < nc; ++ni) {
                    if (graph.node(ni).domain_id != d) { continue; }
                    const auto &in_f = _domains[d].io_plan.input_fields[ni];
                    const auto &rel_f = _domains[d].io_plan.relocation_fields[ni];
                    if (std::find(in_f.begin(), in_f.end(), r) != in_f.end() ||
                        std::find(rel_f.begin(), rel_f.end(), r) != rel_f.end()) {
                        _domains[d].needed_reserved[r] = true;
                        break;
                    }
                }
                const auto &bf = boundary_fields_per_domain[d];
                if (std::find(bf.begin(), bf.end(), r) != bf.end()) {
                    _domains[d].needed_reserved[r] = true;
                }
                if (!_domains[d].needed_reserved[r]) {
                    for (size_t bi = 0u; bi < _extension_boundaries.size(); ++bi) {
                        if (_extension_boundary_domains[bi] != d) { continue; }
                        const auto &b = _extension_boundaries[bi];
                        if (std::find(b.source_store.slots.begin(), b.source_store.slots.end(), r) !=
                                b.source_store.slots.end() ||
                            std::find(b.target_live.slots.begin(), b.target_live.slots.end(), r) !=
                                b.target_live.slots.end()) {
                            _domains[d].needed_reserved[r] = true;
                            break;
                        }
                    }
                }
            }
        }
        for (size_t d = G; d-- > 1u;) {
            for (size_t r = 0u; r < CoroFrameDesc::reserved_field_count; ++r) {
                if (_domains[d].needed_reserved[r]) {
                    _domains[_domains[d].parent_domain_id].needed_reserved[r] = true;
                }
            }
        }

        // Build per-domain omitted shared_read sets, standalone sets, SOA layouts, and GPU frame buffers.
        for (size_t d = 0u; d < G; ++d) {
            auto &dom = _domains[d];
            const auto &desc = _domain_frame_descs[d];
            const size_t fc = desc.frame_field_count();
            dom.omitted_field_flags.assign(fc, 0u);
            luisa::vector<size_t> omitted_fields;
            if (d > 0u && dom.owner_jg != nullptr && dom.owner_jg->is_joined) {
                for (const auto &m : dom.owner_jg->shared_read_mappings) {
                    if (m.child_field_index < CoroFrameDesc::reserved_field_count) { continue; }
                    if (dom.parent_slot_field && m.child_field_index == *dom.parent_slot_field) {
                        continue;
                    }
                    bool keep_local = false;
                    for (const auto &sm : dom.owner_jg->seed_mappings) {
                        if (sm.child_field_index == m.child_field_index) { keep_local = true; break; }
                    }
                    if (!keep_local && dom.owner_je != nullptr) {
                        for (const auto &wb : dom.owner_je->writeback_mappings) {
                            if (wb.child_field_index == m.child_field_index) { keep_local = true; break; }
                        }
                    }
                    if (!keep_local) {
                        const auto &bf = boundary_fields_per_domain[d];
                        if (std::find(bf.begin(), bf.end(), m.child_field_index) != bf.end()) {
                            keep_local = true;
                        }
                    }
                    if (!keep_local) {
                        _append_unique(omitted_fields, m.child_field_index);
                        if (m.child_field_index < fc) {
                            dom.omitted_field_flags[m.child_field_index] = 1u;
                        }
                    }
                }
            }
            luisa::sort(omitted_fields.begin(), omitted_fields.end());

            luisa::vector<size_t> standalone;
            for (size_t r = 0u; r < CoroFrameDesc::reserved_field_count; ++r) {
                if (dom.needed_reserved[r]) { _append_unique(standalone, r); }
            }
            if (dom.parent_slot_field) { _append_unique(standalone, *dom.parent_slot_field); }
            for (size_t se_i = 0u; se_i < graph.spawn_edge_count(); ++se_i) {
                const auto &se = graph.spawn_edge(se_i);
                if (se.parent_domain_id != d) { continue; }
                if (se.join_counter_field) { _append_unique(standalone, *se.join_counter_field); }
                for (const auto &jg : se.jobs) {
                    for (const auto &m : jg.shared_read_mappings) {
                        _append_unique(standalone, m.parent_field_index);
                    }
                    for (const auto &m : jg.seed_mappings) {
                        _append_unique(standalone, m.parent_field_index);
                    }
                }
            }
            for (size_t je_i = 0u; je_i < graph.join_edge_count(); ++je_i) {
                const auto &je = graph.join_edge(je_i);
                if (je.parent_domain_id == d) {
                    for (const auto &wb : je.writeback_mappings) {
                        _append_unique(standalone, wb.parent_field_index);
                    }
                }
                if (je.child_domain_id == d) {
                    for (const auto &wb : je.writeback_mappings) {
                        _append_unique(standalone, wb.child_field_index);
                    }
                }
            }
            if (d > 0u && dom.owner_jg != nullptr) {
                for (const auto &m : dom.owner_jg->seed_mappings) {
                    _append_unique(standalone, m.child_field_index);
                }
                for (const auto &m : dom.owner_jg->shared_read_mappings) {
                    if (dom.omitted_field_flags[m.child_field_index] == 0u) {
                        _append_unique(standalone, m.child_field_index);
                    }
                }
            }
            for (size_t f : boundary_fields_per_domain[d]) {
                _append_unique(standalone, f);
            }

            luisa::vector<luisa::vector<size_t>> active_sets;
            auto push_non_empty = [&](const luisa::vector<size_t> &v) {
                luisa::vector<size_t> filtered;
                for (size_t f : v) {
                    if (f < fc && dom.omitted_field_flags[f] == 0u) {
                        filtered.emplace_back(f);
                    }
                }
                if (!filtered.empty()) { active_sets.emplace_back(std::move(filtered)); }
            };
            for (size_t ni = 0u; ni < nc; ++ni) {
                if (graph.node(ni).domain_id != d) { continue; }
                push_non_empty(dom.io_plan.input_fields[ni]);
                push_non_empty(dom.io_plan.relocation_fields[ni]);
                for (const auto &out_vec : dom.io_plan.transition_output_fields[ni]) {
                    push_non_empty(out_vec);
                }
            }
            for (size_t bi = 0u; bi < _extension_boundaries.size(); ++bi) {
                if (_extension_boundary_domains[bi] == d) {
                    push_non_empty(_extension_boundaries[bi].source_store.slots);
                }
            }
            if (!standalone.empty()) {
                active_sets.emplace_back(standalone);
            }

            const bool disable_packed_soa = _parse_bool_env("LUISA_CORO_DISABLE_PACKED_SOA", false);
            if (_config.global_memory_soa && !disable_packed_soa) {
                dom.layout = CoroFrameStorageLayout::make_packed_runtime_soa(
                    desc, dom.capacity, active_sets, standalone, false,
                    _config.frame_pack_min_jaccard_pct, omitted_fields);
            } else if (_config.global_memory_soa) {
                dom.layout = CoroFrameStorageLayout::make_runtime_soa(
                    desc, dom.capacity, omitted_fields);
            } else {
                dom.layout = CoroFrameStorageLayout::make_aos(desc, dom.capacity);
            }
            dom.frame_buffer = _device->create_byte_buffer(
                std::max<size_t>(dom.layout.size_bytes, 16u));
        }

        // Assign monotonic ring queues.
        uint32_t ring_cursor = 0u;
        for (size_t d = 0u; d < G; ++d) {
            const auto &q = _add_queue(
                QueueInfo::Kind::free_pool, static_cast<uint32_t>(d), d, ring_cursor);
            _domains[d].free_queue_id = q.tail_index;
        }

        _nodes.resize(nc);
        _node_targets.resize(nc);
        _node_is_terminal.resize(nc, false);
        _last_dispatch_stats.continuations.clear();
        _last_dispatch_stats.continuations.reserve(nc);
        for (size_t i = 0u; i < nc; ++i) {
            const auto &gn = graph.node(i);
            const size_t d = gn.domain_id;
            _node_targets[i] = gn.targets;
            _node_is_terminal[i] = gn.is_terminal;
            _nodes[i].domain_id = static_cast<uint32_t>(d);
            _nodes[i].block_size = _config.execution_block_size;
            _nodes[i].is_runnable =
                i != _domains[d].entry_node_index &&
                gn.role == CoroGraph::Node::Role::continuation;
            if (_nodes[i].is_runnable) {
                const auto &q = _add_queue(
                    QueueInfo::Kind::node, static_cast<uint32_t>(d), i, ring_cursor);
                _nodes[i].queue_id = q.tail_index;
            }
            _last_dispatch_stats.continuations.emplace_back(
                WavefrontCoroContinuationStats{
                    .index = i,
                    .token = gn.token,
                    .name = gn.name});
        }
        for (const auto &ov : _config.continuation_block_sizes) {
            const auto *node = graph.node_by_name(ov.continuation);
            LUISA_ASSERT(node != nullptr && node->index < nc && _nodes[node->index].is_runnable,
                         "Wavefront block-size override '{}' does not name a runnable continuation.",
                         ov.continuation);
            LUISA_ASSERT(ov.execution_block_size >= 32u && ov.execution_block_size <= 1024u &&
                             ov.execution_block_size % 32u == 0u,
                         "Wavefront continuation '{}' block size {} must be a multiple of 32 in [32, 1024].",
                         ov.continuation, ov.execution_block_size);
            _nodes[node->index].block_size = ov.execution_block_size;
        }

        // Register spawn sites & join counter slices.
        _spawn_sites.resize(graph.spawn_edge_count());
        uint32_t jc_offset = 0u;
        for (size_t se_i = 0u; se_i < graph.spawn_edge_count(); ++se_i) {
            const auto &se = graph.spawn_edge(se_i);
            auto &site = _spawn_sites[se_i];
            site.site_index = se.site_index;
            site.parent_domain_id = static_cast<uint32_t>(se.parent_domain_id);
            site.depth = static_cast<uint32_t>(se.depth);
            site.from_node_index = se.from_node_index;
            site.after_spawn_node_index = se.after_spawn_node_index;
            site.stolen_entry_node_index = se.stolen_entry_node_index;
            site.join_wait_node_index = se.join_wait_node_index;
            site.spawn_token = static_cast<uint32_t>(se.spawn_token);
            site.join_token = se.join_token ? static_cast<uint32_t>(*se.join_token) : 0u;
            site.is_joined = se.is_joined;
            site.has_stolen_job = se.has_stolen_job;
            site.needs_join_counter = se.is_joined || se.has_stolen_job;
            const auto &sq = _add_queue(
                QueueInfo::Kind::spawner, site.parent_domain_id, se_i, ring_cursor);
            site.spawner_queue_id = sq.tail_index;
            if (site.needs_join_counter) {
                site.join_counter_offset = jc_offset;
                jc_offset += _domains[site.parent_domain_id].capacity;
            }
            uint32_t joined_children = 0u;
            site.child_domains.reserve(se.jobs.size());
            for (const auto &jg : se.jobs) {
                site.child_domains.emplace_back(static_cast<uint32_t>(jg.child_domain_id));
                if (jg.is_joined) { ++joined_children; }
            }
            site.initial_join_count = joined_children + (site.has_stolen_job ? 1u : 0u);
            for (size_t je_i = 0u; je_i < graph.join_edge_count(); ++je_i) {
                const auto &je = graph.join_edge(je_i);
                if (je.parent_domain_id != se.parent_domain_id ||
                    je.site_index != se.site_index ||
                    je.after_spawn_node_index != se.after_spawn_node_index) {
                    continue;
                }
                site.join_edge_indices.emplace_back(je_i);
                for (const auto &wb : je.writeback_mappings) {
                    _append_unique(site.sibling_wb_parent_fields, wb.parent_field_index);
                }
            }
        }
        _total_join_counter_slots = jc_offset;

        // Extension routes and queues.
        _extension_routes.resize(nc);
        _last_dispatch_stats.extensions.clear();
        for (size_t bi = 0u; bi < _extension_boundaries.size(); ++bi) {
            const auto &b = _extension_boundaries[bi];
            if (b.stages.empty()) { continue; }
            const size_t dom_id = _extension_boundary_domains[bi];
            auto &routes = _extension_routes[b.from_index];
            auto store_fields = _filter_local_store_fields(dom_id, b.source_store.slots);
            routes.emplace_back(ExtensionRoute{
                .token = static_cast<uint32_t>(b.token),
                .boundary_index = static_cast<uint32_t>(b.index),
                .source_store_fields = std::move(store_fields)});
            for (const auto &st : b.stages) {
                LUISA_ASSERT(st.extension_index < b.extensions.size() &&
                                 b.extensions[st.extension_index] != nullptr,
                             "Invalid extension stage index on boundary {}.", b.index);
                const size_t stage_idx = _extension_stages.size();
                const auto &eq = _add_queue(
                    QueueInfo::Kind::extension, static_cast<uint32_t>(dom_id),
                    stage_idx, ring_cursor);
                const auto *ext = b.extensions[st.extension_index].get();
                _extension_stages.emplace_back(RegisteredExtStage{
                    .stage = WavefrontCoroExtensionStage{
                        .queue_index = eq.tail_index,
                        .boundary = &b,
                        .extension = ext,
                        .dataflow = &st},
                    .domain_id = static_cast<uint32_t>(dom_id),
                    .depth = _domains[dom_id].depth,
                    .queue_id = eq.tail_index});
                _last_dispatch_stats.extensions.emplace_back(
                    WavefrontCoroExtensionStats{
                        .queue_index = eq.tail_index,
                        .boundary_index = b.index,
                        .extension_index = st.extension_index,
                        .schema = luisa::string{ext->schema()}});
            }
        }

        _ring_slots_buffer = _device->create_buffer<uint>(std::max<size_t>(ring_cursor, 1u));
        _tails_buffer = _device->create_buffer<uint>(std::max<size_t>(_queues.size(), 1u));
        _spawn_join_counters = _device->create_buffer<uint>(
            std::max<size_t>(_total_join_counter_slots, 1u));
        _ext_scratch_indices = _device->create_buffer<uint>(
            std::max<size_t>(_max_domain_capacity, 1u));
        _admit_child_heads_buffer = _device->create_buffer<uint>(
            std::max<size_t>(_max_jobs_per_site, 1u));
        const size_t route_count = std::max<size_t>(_extension_boundaries.size(), 1u);
        _extension_route_table.assign(route_count, kInvalidQueue);
        _extension_route_buffer = _device->create_buffer<uint>(route_count);
    }

    void _compile_all_shaders(const Coro &coro) noexcept {
        const auto &graph = coro.graph();
        const size_t G = _domains.size();
        const size_t nc = _nodes.size();
        const bool soa = _config.global_memory_soa;
        const bool has_extensions = !_extension_stages.empty();

        // 1. Utility queue & init shaders
        {
            luisa::vector<uint32_t> free_bases(G, 0u);
            luisa::vector<uint32_t> free_caps(G, 0u);
            for (size_t d = 0u; d < G; ++d) {
                const auto &fq = _queues[_domains[d].free_queue_id];
                free_bases[d] = fq.ring_base;
                free_caps[d] = fq.capacity;
            }
            Kernel1D init_k = [G, free_bases = std::move(free_bases),
                               free_caps = std::move(free_caps),
                               total_jc = _total_join_counter_slots](
                                  BufferUInt rings, BufferUInt join_counters) noexcept {
                auto x = dispatch_x();
                dsl::if_(x < total_jc, [&] {
                    join_counters.write(x, 0u);
                });
                for (size_t d = 0u; d < G; ++d) {
                    dsl::if_(x < free_caps[d], [&] {
                        rings.write(free_bases[d] + x, x);
                    });
                }
            };
            _compile_shader(_init_shader, std::move(init_k),
                            "wavefront_spawn_init", "wavefront_spawn_init");

            Kernel1D unwrap_k = [](BufferUInt rings, BufferUInt dst, UInt4 src_desc) noexcept {
                auto x = dispatch_x();
                dsl::if_(x >= src_desc.w, [] { dsl::return_(); });
                auto rcap = compute::max(src_desc.y, 1u);
                auto slot = rings.read(src_desc.x + ((src_desc.z + x) % rcap));
                dst.write(x, slot);
            };
            _compile_shader(_unwrap_ring_shader, std::move(unwrap_k),
                            "wavefront_spawn_unwrap", "wavefront_spawn_unwrap");

            Kernel1D enq_k = [](BufferUInt src, BufferUInt rings, BufferUInt tails,
                                UInt4 dst_desc) noexcept {
                auto x = dispatch_x();
                dsl::if_(x >= dst_desc.w, [] { dsl::return_(); });
                auto slot = src.read(x);
                auto pos = tails.atomic(dst_desc.z).fetch_add(1u);
                rings.write(dst_desc.x + (pos % compute::max(dst_desc.y, 1u)), slot);
            };
            _compile_shader(_enqueue_contiguous_shader, std::move(enq_k),
                            "wavefront_spawn_enqueue", "wavefront_spawn_enqueue");

            Kernel1D enq_filt_k = [](BufferUInt src, BufferUInt flags,
                                     BufferUInt rings, BufferUInt tails,
                                     UInt4 ready_desc, UInt4 unready_desc) noexcept {
                auto x = dispatch_x();
                dsl::if_(x >= ready_desc.w, [] { dsl::return_(); });
                auto slot = src.read(x);
                auto ready = flags.read(x) != 0u;
                dsl::if_(ready, [&] {
                    auto pos = tails.atomic(ready_desc.z).fetch_add(1u);
                    rings.write(ready_desc.x + (pos % compute::max(ready_desc.y, 1u)), slot);
                });
                dsl::if_(!ready, [&] {
                    auto pos = tails.atomic(unready_desc.z).fetch_add(1u);
                    rings.write(unready_desc.x + (pos % compute::max(unready_desc.y, 1u)), slot);
                });
            };
            _compile_shader(_enqueue_filtered_shader, std::move(enq_filt_k),
                            "wavefront_spawn_enqueue_filtered", "wavefront_spawn_enqueue_filtered");
        }

        // 2. Entry generate kernel (domain 0)
        {
            const auto &dom0 = _domains[0];
            luisa::unordered_map<size_t, ByteBuffer *> needed_bufs;
            needed_bufs.emplace(0u, &_domains[0].frame_buffer);
            Kernel1D k_gen = [this, &coro, &dom0, needed_bufs = std::move(needed_bufs),
                              soa, has_extensions,
                              exec_bs = _nodes[0].block_size](
                                 BufferUInt rings, BufferUInt tails,
                                 UInt4 gen_desc, UInt global_start, UInt count,
                                 UInt3 dispatch_shape, Var<Args>... k_args) noexcept {
                compute::set_block_size(exec_bs);
                auto x = dispatch_x();
                dsl::if_(x >= count, [] { dsl::return_(); });

                auto free_rcap = compute::max(gen_desc.y, 1u);
                auto slot = rings.read(gen_desc.x + ((gen_desc.z + x) % free_rcap));
                auto logical_id = _dispatch_id_from_linear_index(global_start + x, dispatch_shape);
                auto frame = coro.instantiate(logical_id, dispatch_shape);
                frame.target_token = 0u;
                coro.entry()(frame, k_args...);

                auto *fb = luisa::compute::detail::FunctionBuilder::current();
                luisa::unordered_map<size_t, Expr<ByteBuffer>> buf_exprs;
                for (auto [di, bptr] : needed_bufs) {
                    buf_exprs.emplace(di, Expr<ByteBuffer>{*bptr});
                }
                const auto &buf0 = buf_exprs.at(0u);
                for (size_t r = 0u; r < CoroFrameDesc::reserved_field_count; ++r) {
                    if (dom0.needed_reserved[r]) {
                        _write_physical_field_expr(
                            buf0, slot, dom0.capacity, dom0.layout, soa, r,
                            fb->member(Type::of<uint>(), frame.expression(), r));
                    }
                }
                auto join_counters = Expr<Buffer<uint>>{_spawn_join_counters};
                luisa::optional<Expr<Buffer<uint>>> ext_table;
                if (has_extensions) { ext_table.emplace(_extension_route_buffer); }
                _emit_route_transition(
                    coro, 0u, 0u, frame, slot, buf_exprs, rings, tails, join_counters, ext_table);
            };
            _compile_shader(_gen_kernel, std::move(k_gen),
                            "wavefront_generate", "wavefront_generate/<entry>", 0u);
        }

        // 3. Per-SpawnEdge admit shaders
        for (size_t se_i = 0u; se_i < _spawn_sites.size(); ++se_i) {
            const auto &se = graph.spawn_edge(se_i);
            auto &site = _spawn_sites[se_i];
            const size_t pd = se.parent_domain_id;
            luisa::unordered_map<size_t, ByteBuffer *> needed_bufs;
            needed_bufs.emplace(pd, &_domains[pd].frame_buffer);
            luisa::vector<luisa::vector<ResolvedField>> resolved_seeds(se.jobs.size());
            luisa::vector<luisa::vector<std::pair<size_t, ResolvedField>>> resolved_copied_shared(se.jobs.size());

            for (size_t j = 0u; j < se.jobs.size(); ++j) {
                const auto &jg = se.jobs[j];
                const size_t cd = jg.child_domain_id;
                needed_bufs.emplace(cd, &_domains[cd].frame_buffer);
                resolved_seeds[j].reserve(jg.seed_mappings.size());
                for (const auto &m : jg.seed_mappings) {
                    auto res = _resolve_physical_field(pd, m.parent_field_index);
                    needed_bufs.emplace(res.domain_id, &_domains[res.domain_id].frame_buffer);
                    for (size_t hd : res.hop_domains) {
                        needed_bufs.emplace(hd, &_domains[hd].frame_buffer);
                        needed_bufs.emplace(_domains[hd].parent_domain_id,
                                            &_domains[_domains[hd].parent_domain_id].frame_buffer);
                    }
                    resolved_seeds[j].emplace_back(std::move(res));
                }
                for (const auto &m : jg.shared_read_mappings) {
                    if (!_is_field_omitted(cd, m.child_field_index)) {
                        auto res = _resolve_physical_field(pd, m.parent_field_index);
                        needed_bufs.emplace(res.domain_id, &_domains[res.domain_id].frame_buffer);
                        for (size_t hd : res.hop_domains) {
                            needed_bufs.emplace(hd, &_domains[hd].frame_buffer);
                            needed_bufs.emplace(_domains[hd].parent_domain_id,
                                                &_domains[_domains[hd].parent_domain_id].frame_buffer);
                        }
                        resolved_copied_shared[j].emplace_back(m.child_field_index, std::move(res));
                    }
                }
            }

            const auto &sp_q = _queues[site.spawner_queue_id];
            Kernel1D admit_k = [this, &se, &site, sp_q,
                                needed_bufs = std::move(needed_bufs),
                                resolved_seeds = std::move(resolved_seeds),
                                resolved_copied_shared = std::move(resolved_copied_shared),
                                pd, soa](
                                   BufferUInt rings, BufferUInt tails,
                                   BufferUInt join_counters, BufferUInt child_heads,
                                   UInt spawner_head, UInt count) noexcept {
                auto x = dispatch_x();
                dsl::if_(x >= count, [] { dsl::return_(); });

                luisa::unordered_map<size_t, Expr<ByteBuffer>> buf_exprs;
                for (auto [di, bptr] : needed_bufs) {
                    buf_exprs.emplace(di, Expr<ByteBuffer>{*bptr});
                }

                auto parent_slot = rings.read(sp_q.ring_base + ((spawner_head + x) % sp_q.ring_cap));
                if (site.needs_join_counter) {
                    join_counters.write(site.join_counter_offset + parent_slot, site.initial_join_count);
                }

                const auto &pdom = _domains[pd];
                const auto &pdesc = _domain_frame_descs[pd];
                const auto &pbuf = buf_exprs.at(pd);
                luisa::unordered_map<size_t, UInt> cached_anc_slots;

                auto copy_resolved_field = [&](size_t target_cd, const UInt &child_slot,
                                               size_t child_field_idx, const ResolvedField &rf) {
                    const auto &cdom = _domains[target_cd];
                    const auto &cdesc = _domain_frame_descs[target_cd];
                    const auto &anc_dom = _domains[rf.domain_id];
                    const auto &anc_desc = _domain_frame_descs[rf.domain_id];
                    LUISA_ASSERT(anc_desc.frame_field_type(rf.field_index) ==
                                     cdesc.frame_field_type(child_field_idx),
                                 "Spawn mapping field type mismatch.");
                    UInt src_slot = rf.hop_domains.empty() ?
                                        parent_slot :
                                        _resolve_ancestor_slot(
                                            rf.hop_domains, parent_slot, buf_exprs, cached_anc_slots);
                    auto *val = _read_physical_field_expr(
                        buf_exprs.at(rf.domain_id), src_slot, anc_dom.capacity, anc_desc,
                        anc_dom.layout, soa, rf.field_index);
                    _write_physical_field_expr(
                        buf_exprs.at(target_cd), child_slot, cdom.capacity, cdom.layout,
                        soa, child_field_idx, val);
                };

                for (size_t j = 0u; j < se.jobs.size(); ++j) {
                    const auto &jg = se.jobs[j];
                    const size_t cd = jg.child_domain_id;
                    const auto &cdom = _domains[cd];
                    const auto &cbuf = buf_exprs.at(cd);
                    const auto &cfq = _queues[cdom.free_queue_id];
                    auto chead = child_heads.read(static_cast<uint>(j));
                    auto child_slot = rings.read(cfq.ring_base + ((chead + x) % cfq.ring_cap));

                    for (size_t r = 0u; r < CoroFrameDesc::reserved_field_count; ++r) {
                        if (cdom.needed_reserved[r]) {
                            auto *rval = _read_physical_field_expr(
                                pbuf, parent_slot, pdom.capacity, pdesc, pdom.layout, soa, r);
                            _write_physical_field_expr(
                                cbuf, child_slot, cdom.capacity, cdom.layout, soa, r, rval);
                        }
                    }
                    if (jg.is_joined) {
                        const size_t ps_field = *cdom.parent_slot_field;
                        _write_physical_field_expr(
                            cbuf, child_slot, cdom.capacity, cdom.layout, soa, ps_field,
                            luisa::compute::detail::extract_expression(parent_slot));
                    }
                    for (size_t mi = 0u; mi < jg.seed_mappings.size(); ++mi) {
                        copy_resolved_field(cd, child_slot, jg.seed_mappings[mi].child_field_index,
                                            resolved_seeds[j][mi]);
                    }
                    for (const auto &[cf, rf] : resolved_copied_shared[j]) {
                        copy_resolved_field(cd, child_slot, cf, rf);
                    }
                    const auto &centry_q = _queues[_nodes[jg.child_entry_node_index].queue_id];
                    _emit_enqueue(rings, tails, centry_q, child_slot);
                }

                if (site.has_stolen_job) {
                    const auto &st_q = _queues[_nodes[*site.stolen_entry_node_index].queue_id];
                    _emit_enqueue(rings, tails, st_q, parent_slot);
                } else if (!site.is_joined) {
                    const auto &af_q = _queues[_nodes[site.after_spawn_node_index].queue_id];
                    _emit_enqueue(rings, tails, af_q, parent_slot);
                }
            };
            const luisa::string s_name = se.name.empty() ?
                                             luisa::format("site_{}", se_i) :
                                             se.name;
            _compile_shader(site.admit_shader, std::move(admit_k),
                            luisa::format("wavefront_spawn_admit_{}", se_i),
                            luisa::format("wavefront_spawn_admit_{}/{}", se_i, s_name));
        }

        // 4. Runnable continuation kernels across all domains
        _resume_kernels.resize(nc);
        for (size_t ni = 0u; ni < nc; ++ni) {
            if (!_nodes[ni].is_runnable) { continue; }
            auto cont_sub = coro[ni];
            if (!cont_sub) { continue; }
            const size_t d = _nodes[ni].domain_id;
            const auto &dom = _domains[d];
            const auto &desc = _domain_frame_descs[d];

            luisa::vector<size_t> local_inputs;
            luisa::vector<std::pair<size_t, ResolvedField>> ancestor_inputs;
            luisa::unordered_map<size_t, ByteBuffer *> needed_bufs;
            needed_bufs.emplace(d, &_domains[d].frame_buffer);

            for (size_t f : dom.io_plan.input_fields[ni]) {
                if (_is_field_omitted(d, f)) {
                    auto rf = _resolve_physical_field(d, f);
                    needed_bufs.emplace(rf.domain_id, &_domains[rf.domain_id].frame_buffer);
                    for (size_t hd : rf.hop_domains) {
                        needed_bufs.emplace(hd, &_domains[hd].frame_buffer);
                        needed_bufs.emplace(_domains[hd].parent_domain_id,
                                            &_domains[_domains[hd].parent_domain_id].frame_buffer);
                    }
                    ancestor_inputs.emplace_back(f, std::move(rf));
                } else {
                    local_inputs.emplace_back(f);
                }
            }
            if (d > 0u && dom.owner_je != nullptr &&
                std::find(_node_targets[ni].begin(), _node_targets[ni].end(),
                          dom.owner_je->child_exit_node_index) != _node_targets[ni].end()) {
                const size_t pd = dom.owner_je->parent_domain_id;
                needed_bufs.emplace(pd, &_domains[pd].frame_buffer);
            }

            uint max_regs = 0u;
            const auto &node_name = graph.node(ni).name;
            for (const auto &[name, limit] : _config.continuation_register_limits) {
                if (name == node_name && limit != 0u) {
                    max_regs = limit;
                    break;
                }
            }

            Kernel1D k_cont = [this, &coro, &dom, &desc, ni, d, soa, has_extensions,
                               local_inputs = std::move(local_inputs),
                               ancestor_inputs = std::move(ancestor_inputs),
                               needed_bufs = std::move(needed_bufs),
                               exec_bs = _nodes[ni].block_size](
                                  BufferUInt external_indices, BufferUInt rings,
                                  BufferUInt tails, UInt4 index_desc,
                                  Var<Args>... k_args) noexcept {
                compute::set_block_size(exec_bs);
                auto x = dispatch_x();
                dsl::if_(x >= index_desc.w, [] { dsl::return_(); });

                auto slot = def(0u);
                dsl::if_(index_desc.y != 0u, [&] {
                    auto rcap = compute::max(index_desc.y, 1u);
                    slot = rings.read(index_desc.x + ((index_desc.z + x) % rcap));
                });
                dsl::if_(index_desc.y == 0u, [&] {
                    slot = external_indices.read(index_desc.x + x);
                });

                luisa::unordered_map<size_t, Expr<ByteBuffer>> buf_exprs;
                for (auto [di, bptr] : needed_bufs) {
                    buf_exprs.emplace(di, Expr<ByteBuffer>{*bptr});
                }
                const auto &dom_buf = buf_exprs.at(d);

                auto frame = CoroFrame::create(&desc);
                if (!local_inputs.empty()) {
                    coro_frame_load_into(
                        frame, dom_buf, slot, dom.capacity, dom.layout, soa,
                        luisa::span{local_inputs}, false, false);
                }
                if (!ancestor_inputs.empty()) {
                    auto *fb = luisa::compute::detail::FunctionBuilder::current();
                    luisa::unordered_map<size_t, UInt> cached_anc_slots;
                    for (const auto &[child_f, rf] : ancestor_inputs) {
                        const auto &anc_dom = _domains[rf.domain_id];
                        const auto &anc_desc = _domain_frame_descs[rf.domain_id];
                        const Type *ftype = desc.frame_field_type(child_f);
                        LUISA_ASSERT(anc_desc.frame_field_type(rf.field_index) == ftype,
                                     "Ancestor shared_read field type mismatch.");
                        UInt anc_slot = _resolve_ancestor_slot(
                            rf.hop_domains, slot, buf_exprs, cached_anc_slots);
                        auto *val_expr = _read_physical_field_expr(
                            buf_exprs.at(rf.domain_id), anc_slot, anc_dom.capacity,
                            anc_desc, anc_dom.layout, soa, rf.field_index);
                        auto *member = fb->member(ftype, frame.expression(), child_f);
                        fb->assign(member, val_expr);
                    }
                }

                frame.target_token = CoroFrame::TERMINAL_TOKEN;
                coro[ni](frame, k_args...);

                auto join_counters = Expr<Buffer<uint>>{_spawn_join_counters};
                luisa::optional<Expr<Buffer<uint>>> ext_table;
                if (has_extensions) { ext_table.emplace(_extension_route_buffer); }
                _emit_route_transition(
                    coro, d, ni, frame, slot, buf_exprs, rings, tails, join_counters, ext_table);
            };
            _compile_shader(_resume_kernels[ni], std::move(k_cont),
                            luisa::format("wavefront_resume_{}", ni),
                            luisa::format("wavefront_resume_{}/{}", ni, node_name),
                            max_regs);
        }
    }

    void _finalize_extension_handlers() noexcept {
        if (_extension_handlers_finalized) { return; }
        _extension_route_table.assign(std::max<size_t>(_extension_boundaries.size(), 1u), kInvalidQueue);
        for (size_t bi = 0u; bi < _extension_boundaries.size(); ++bi) {
            const auto &b = _extension_boundaries[bi];
            luisa::vector<size_t> active;
            for (size_t si = 0u; si < _extension_stages.size(); ++si) {
                auto &reg = _extension_stages[si];
                if (reg.stage.boundary != &b) { continue; }
                const auto *ext = reg.stage.extension;
                if (reg.handler != nullptr) {
                    active.emplace_back(si);
                    continue;
                }
                LUISA_ASSERT(ext != nullptr, "Coroutine Extension stage is null.");
                LUISA_ASSERT(
                    ext->is_annotation(),
                    "Wavefront scheduler has no handler for semantic Extension '{}' v{} at boundary {}.",
                    ext->schema(), ext->version(), b.index);
                LUISA_ASSERT(
                    reg.stage.dataflow->def.slots.empty(),
                    "Unhandled coroutine annotation '{}' at boundary {} writes frame state.",
                    ext->schema(), b.index);
                switch (ext->fallback()) {
                    case CoroSuspendFallback::ignore: break;
                    case CoroSuspendFallback::warn:
                        LUISA_WARNING("Wavefront scheduler ignoring annotation '{}' v{} at boundary {}.",
                                      ext->schema(), ext->version(), b.index);
                        break;
                    case CoroSuspendFallback::reject:
                        LUISA_ERROR_WITH_LOCATION(
                            "Wavefront scheduler missing required annotation handler '{}' v{} at boundary {}.",
                            ext->schema(), ext->version(), b.index);
                }
            }
            if (active.empty()) { continue; }
            _extension_route_table[b.index] = _extension_stages[active.front()].queue_id;
            const uint32_t target_node_q = _nodes[b.to_index].queue_id;
            LUISA_ASSERT(target_node_q != kInvalidQueue,
                         "Extension boundary {} target node {} is not runnable.",
                         b.index, b.to_index);
            for (size_t k = 0u; k < active.size(); ++k) {
                auto &reg = _extension_stages[active[k]];
                reg.execution = reg.handler->execution();
                reg.is_blocking_async =
                    reg.execution == WavefrontCoroExtensionExecution::blocking_async;
                reg.next_queue_id = (k + 1u < active.size()) ?
                                        _extension_stages[active[k + 1u]].queue_id :
                                        target_node_q;
            }
            // Group trailing before_resume handlers for immediate handoff to target_ni.
            size_t suffix = active.size();
            while (suffix > 0u &&
                   _extension_stages[active[suffix - 1u]].execution ==
                       WavefrontCoroExtensionExecution::before_resume) {
                --suffix;
            }
            if (suffix < active.size()) {
                luisa::vector<size_t> chain(active.begin() + static_cast<std::ptrdiff_t>(suffix),
                                            active.end());
                _extension_stages[chain.front()].before_resume_chain = std::move(chain);
            }
        }
        // Coalesce compatible before_resume suffix queues within the same domain.
        luisa::vector<uint32_t> canonical(_queues.size());
        for (size_t q = 0u; q < _queues.size(); ++q) { canonical[q] = static_cast<uint32_t>(q); }
        using BatchEntry = detail::WavefrontCoroResumeBatchEntry;
        luisa::vector<luisa::vector<BatchEntry>> batches(_extension_stages.size());
        for (size_t i = 0u; i < _extension_stages.size(); ++i) {
            for (size_t idx : _extension_stages[i].before_resume_chain) {
                batches[i].emplace_back(BatchEntry{
                    .stage = &_extension_stages[idx].stage,
                    .handler = _extension_stages[idx].handler.get()});
            }
        }
        for (size_t i = 0u; i < _extension_stages.size(); ++i) {
            if (batches[i].empty()) { continue; }
            for (size_t j = 0u; j < i; ++j) {
                if (batches[j].empty() || canonical[_extension_stages[j].queue_id] != _extension_stages[j].queue_id) {
                    continue;
                }
                if (_extension_stages[i].domain_id != _extension_stages[j].domain_id) { continue; }
                if (detail::wavefront_coro_resume_batch_compatible(
                        luisa::span<const BatchEntry>{batches[j]},
                        luisa::span<const BatchEntry>{batches[i]})) {
                    canonical[_extension_stages[i].queue_id] = _extension_stages[j].queue_id;
                    break;
                }
            }
        }
        for (auto &rq : _extension_route_table) {
            if (rq != kInvalidQueue && rq < canonical.size()) { rq = canonical[rq]; }
        }
        for (auto &reg : _extension_stages) {
            if (reg.next_queue_id != kInvalidQueue && reg.next_queue_id < canonical.size()) {
                reg.next_queue_id = canonical[reg.next_queue_id];
            }
        }
        _extension_handlers_finalized = true;
    }

public:
    WavefrontSpawnScheduler(Device &device, const Coro &coro, const Config &config) noexcept
        : _config{config}, _device{&device} {
        _prepare_domains_and_queues(coro);
        _compile_all_shaders(coro);
    }

    template<typename Prepare>
    void claim_extension_stages(Stream &stream, Prepare &prepare) noexcept {
        for (size_t bi = 0u; bi < _extension_boundaries.size(); ++bi) {
            const auto &b = _extension_boundaries[bi];
            if (b.stages.empty()) { continue; }
            const size_t dom_id = _extension_boundary_domains[bi];
            auto ctx = WavefrontCoroExtensionPrepareContext{
                .device = *_device,
                .stream = stream,
                .frame_desc = _domain_frame_descs[dom_id],
                .frame_layout = _domains[dom_id].layout,
                .frame_capacity = _domains[dom_id].capacity,
                .global_memory_soa = _config.global_memory_soa,
                .shader_option = _config.shader_option};
            for (size_t si = 0u; si < _extension_stages.size(); ++si) {
                auto &reg = _extension_stages[si];
                if (reg.stage.boundary != &b || reg.handler != nullptr) { continue; }
                luisa::unique_ptr<ExtensionHandler> handler{
                    prepare(ctx, std::as_const(reg.stage))};
                if (handler == nullptr) { continue; }
                LUISA_ASSERT(!handler->name().empty(),
                             "Wavefront Extension handler name must be non-empty.");
                _last_dispatch_stats.extensions[si].handler = luisa::string{handler->name()};
                reg.handler = std::move(handler);
            }
        }
    }

    void dispatch(Stream &stream, uint3 dispatch_size,
                  compute::detail::prototype_to_shader_invocation_t<Args>... args) noexcept {
        _finalize_extension_handlers();
        const uint64_t logical_u64 =
            static_cast<uint64_t>(dispatch_size.x) * dispatch_size.y * dispatch_size.z;
        if (logical_u64 == 0u) { return; }
        LUISA_ASSERT(logical_u64 <= std::numeric_limits<uint32_t>::max(),
                     "Wavefront coroutine logical dispatch size overflows uint32.");
        const uint32_t N = static_cast<uint32_t>(logical_u64);
        _active_root_capacity = std::min(_domains[0].capacity, N);
        const bool report_stats = _config.report_stats || _parse_bool_env("LUISA_CORO_WAVEFRONT_STATS", false);
        const bool verify_queues = _parse_bool_env("LUISA_CORO_WAVEFRONT_VERIFY_QUEUES", false);
        const auto t0 = report_stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

        if (!_extension_stages.empty()) {
            stream << _extension_route_buffer.copy_from(luisa::span{_extension_route_table});
        }

        const size_t G = _domains.size();
        const size_t Q = _queues.size();
        luisa::vector<uint32_t> host_heads(Q, 0u);
        luisa::vector<uint32_t> host_tails(Q, 0u);
        for (size_t d = 0u; d < G; ++d) {
            host_tails[_domains[d].free_queue_id] = _domains[d].capacity;
        }
        stream << _tails_buffer.copy_from(luisa::span{host_tails})
               << _init_shader(_ring_slots_buffer, _spawn_join_counters)
                      .dispatch(std::max({_max_domain_capacity, _total_join_counter_slots, 1u}))
               << synchronize();

        for (auto &c : _last_dispatch_stats.continuations) {
            c.dispatch_count = 0u;
            c.executed_count = 0u;
            c.peak_queued_count = 0u;
        }
        for (auto &e : _last_dispatch_stats.extensions) {
            e.dispatch_count = 0u;
            e.executed_count = 0u;
            e.peak_queued_count = 0u;
        }

        auto q_count = [&](uint32_t qid) noexcept -> uint32_t {
            LUISA_ASSERT(host_tails[qid] >= host_heads[qid],
                         "Wavefront queue {} tail {} < head {}.",
                         qid, host_tails[qid], host_heads[qid]);
            const uint32_t cnt = host_tails[qid] - host_heads[qid];
            LUISA_ASSERT(cnt <= _queues[qid].capacity,
                         "Wavefront queue {} count {} exceeds domain capacity {}.",
                         qid, cnt, _queues[qid].capacity);
            return cnt;
        };

        auto pop_queue = [&](uint32_t qid, uint32_t n) noexcept -> uint32_t {
            const uint32_t old_head = host_heads[qid];
            host_heads[qid] += n;
            return old_head;
        };

        luisa::vector<AsyncInFlightBatch> in_flight_async;
        uint32_t dispatch_counter = 0u;
        uint64_t iteration_count = 0u;
        uint64_t generated_count = 0u;
        uint64_t resumed_count = 0u;
        uint64_t extension_count = 0u;
        uint32_t max_active_count = 0u;
        const uint32_t refill_threshold =
            _config.refill_threshold == 0u ?
                _active_root_capacity / 2u :
                std::min(_config.refill_threshold, _active_root_capacity);

        auto record_queue_peaks = [&]() noexcept {
            if (!report_stats) { return; }
            for (const auto &q : _queues) {
                const uint32_t c = q_count(q.tail_index);
                if (q.kind == QueueInfo::Kind::node) {
                    auto &cs = _last_dispatch_stats.continuations[q.owner_index];
                    cs.peak_queued_count = std::max(cs.peak_queued_count, c);
                } else if (q.kind == QueueInfo::Kind::extension) {
                    auto &es = _last_dispatch_stats.extensions[q.owner_index];
                    es.peak_queued_count = std::max(es.peak_queued_count, c);
                }
            }
            const uint32_t root_busy = _domains[0].capacity - q_count(_domains[0].free_queue_id);
            max_active_count = std::max(max_active_count, root_busy);
        };

        auto sync_tails = [&]() noexcept {
            stream << _tails_buffer.copy_to(luisa::span{host_tails}) << synchronize();
            record_queue_peaks();
        };

        auto verify_invariants = [&]() noexcept {
            if (!verify_queues) { return; }
            luisa::vector<uint32_t> ring_snap(_ring_slots_buffer.size());
            luisa::vector<uint32_t> jc_snap(std::max<size_t>(_total_join_counter_slots, 1u), 0u);
            if (_ring_slots_buffer.size() != 0u) {
                stream << _ring_slots_buffer.copy_to(luisa::span{ring_snap});
            }
            if (_total_join_counter_slots != 0u) {
                stream << _spawn_join_counters.copy_to(
                    luisa::span{jc_snap.data(), _total_join_counter_slots});
            }
            stream << synchronize();

            luisa::vector<luisa::vector<uint32_t>> free_seen(G);
            luisa::vector<luisa::vector<uint32_t>> live_seen(G);
            for (size_t d = 0u; d < G; ++d) {
                free_seen[d].assign(_domains[d].capacity, 0u);
                live_seen[d].assign(_domains[d].capacity, 0u);
            }
            for (size_t qid = 0u; qid < Q; ++qid) {
                const auto &q = _queues[qid];
                const uint32_t cnt = q_count(static_cast<uint32_t>(qid));
                for (uint32_t k = 0u; k < cnt; ++k) {
                    const uint32_t s = ring_snap[q.ring_base + ((host_heads[qid] + k) % q.ring_cap)];
                    LUISA_ASSERT(s < _domains[q.domain_id].capacity,
                                 "Verify queues: out-of-range slot {} in queue {} (domain {}, cap {}).",
                                 s, qid, q.domain_id, _domains[q.domain_id].capacity);
                    if (q.kind == QueueInfo::Kind::free_pool) {
                        ++free_seen[q.domain_id][s];
                    } else {
                        ++live_seen[q.domain_id][s];
                    }
                }
            }
            for (const auto &batch : in_flight_async) {
                if (batch.frame_count == 0u) { continue; }
                const size_t bd = _extension_stages[batch.stage_idx].domain_id;
                luisa::vector<uint32_t> async_slots(batch.frame_count);
                stream << batch.indices_buffer.view(0u, batch.frame_count)
                              .copy_to(luisa::span{async_slots})
                       << synchronize();
                for (uint32_t s : async_slots) {
                    LUISA_ASSERT(s < _domains[bd].capacity,
                                 "Verify queues: out-of-range async slot {} in domain {}.",
                                 s, bd);
                    ++live_seen[bd][s];
                }
            }
            for (size_t d = 0u; d < G; ++d) {
                for (uint32_t s = 0u; s < _domains[d].capacity; ++s) {
                    const uint32_t total = free_seen[d][s] + live_seen[d][s];
                    LUISA_ASSERT(total <= 1u,
                                 "Verify queues: duplicate slot {} in domain {} (free={}, live={}) at iter {}.",
                                 s, d, free_seen[d][s], live_seen[d][s], iteration_count);
                    uint32_t positive_jc = 0u;
                    for (const auto &site : _spawn_sites) {
                        if (!site.needs_join_counter || site.parent_domain_id != d) { continue; }
                        const uint32_t v = jc_snap[site.join_counter_offset + s];
                        LUISA_ASSERT(v <= site.initial_join_count,
                                     "Verify queues: invalid join_counter {} (max {}) at site {} domain {} slot {} iter {}.",
                                     v, site.initial_join_count, site.site_index, d, s, iteration_count);
                        if (v != 0u) { ++positive_jc; }
                    }
                    if (free_seen[d][s] == 1u) {
                        LUISA_ASSERT(positive_jc == 0u,
                                     "Verify queues: free slot {} in domain {} still has nonzero join_counter.",
                                     s, d);
                    } else if (total == 0u) {
                        LUISA_ASSERT(positive_jc > 0u,
                                     "Verify queues: slot {} in domain {} leaked (neither queued, free, nor parked) at iter {}.",
                                     s, d, iteration_count);
                    }
                }
            }
        };

        auto publish_async_batch = [&](size_t batch_vec_idx) noexcept {
            auto batch = std::move(in_flight_async[batch_vec_idx]);
            in_flight_async.erase(in_flight_async.begin() + static_cast<std::ptrdiff_t>(batch_vec_idx));
            const auto &reg = _extension_stages[batch.stage_idx];
            const auto &dom = _domains[reg.domain_id];
            auto cmds = CommandList::create(8u);
            auto ctx = WavefrontCoroAsyncPublishContext{
                .stream = stream,
                .command_list = cmds,
                .frame_buffer = dom.frame_buffer.view(),
                .frame_indices = batch.indices_buffer.view(0u, batch.frame_count),
                .frame_count = batch.frame_count,
                .frame_capacity = dom.capacity,
                .stage = reg.stage,
                .scheduler_snapshot = {},
                .async_ticket = batch.ticket};
            reg.handler->publish_async(ctx);
            const auto &dst_q = _queues[reg.next_queue_id];
            cmds << _enqueue_contiguous_shader(
                        batch.indices_buffer, _ring_slots_buffer, _tails_buffer,
                        make_uint4(dst_q.ring_base, dst_q.ring_cap, dst_q.tail_index, batch.frame_count))
                        .dispatch(batch.frame_count);
            stream << cmds.commit();
            sync_tails();
        };

        auto run_extension_stage = [&](uint32_t qid) noexcept {
            const auto &q = _queues[qid];
            const size_t stage_idx = q.owner_index;
            auto &reg = _extension_stages[stage_idx];
            const auto &dom = _domains[reg.domain_id];
            const uint32_t cnt = q_count(qid);
            const uint32_t head = pop_queue(qid, cnt);
            const uint32_t root_busy = _domains[0].capacity - q_count(_domains[0].free_queue_id);
            const WavefrontCoroSchedulerSnapshot snapshot{
                .iteration = iteration_count,
                .active_frames = root_busy,
                .unspawned_threads = N - dispatch_counter,
                .empty_frame_slots = q_count(_domains[0].free_queue_id),
                .active_frame_capacity = _active_root_capacity,
                .refill_threshold = refill_threshold,
                .valid = true};

            if (reg.is_blocking_async) {
                AsyncInFlightBatch batch;
                batch.stage_idx = stage_idx;
                batch.frame_count = cnt;
                batch.indices_buffer = _device->create_buffer<uint>(cnt);
                stream << _unwrap_ring_shader(
                              _ring_slots_buffer, batch.indices_buffer,
                              make_uint4(q.ring_base, q.ring_cap, head, cnt))
                              .dispatch(cnt);
                auto cmds = CommandList::create(8u);
                auto ctx = WavefrontCoroExtensionDispatchContext{
                    .stream = stream,
                    .frame_buffer = dom.frame_buffer.view(),
                    .frame_indices = batch.indices_buffer.view(0u, cnt),
                    .frame_count = cnt,
                    .frame_capacity = dom.capacity,
                    .logical_dispatch_size = dispatch_size,
                    .stage = reg.stage,
                    .command_list = reg.handler->supports_command_list() ? &cmds : nullptr,
                    .source_queue_token = static_cast<uint32_t>(reg.stage.boundary->token),
                    .scan_count = cnt,
                    .scheduler_snapshot = snapshot};
                const bool accepted = reg.handler->submit_async(ctx);
                if (!cmds.empty()) { stream << cmds.commit(); }
                LUISA_ASSERT(accepted, "Blocking async handler declined non-empty batch.");
                batch.ticket = ctx.async_ticket;
                in_flight_async.emplace_back(std::move(batch));
                _last_dispatch_stats.extensions[stage_idx].dispatch_count++;
                _last_dispatch_stats.extensions[stage_idx].executed_count += cnt;
                extension_count += cnt;
                sync_tails();
                return;
            }

            stream << _unwrap_ring_shader(
                          _ring_slots_buffer, _ext_scratch_indices,
                          make_uint4(q.ring_base, q.ring_cap, head, cnt))
                          .dispatch(cnt);

            if (!reg.before_resume_chain.empty()) {
                BufferView<uint> cur_view = _ext_scratch_indices.view(0u, cnt);
                for (size_t s_i : reg.before_resume_chain) {
                    auto &sreg = _extension_stages[s_i];
                    auto cmds = CommandList::create(8u);
                    auto ctx = WavefrontCoroExtensionDispatchContext{
                        .stream = stream,
                        .frame_buffer = dom.frame_buffer.view(),
                        .frame_indices = cur_view,
                        .frame_count = cnt,
                        .frame_capacity = dom.capacity,
                        .logical_dispatch_size = dispatch_size,
                        .stage = sreg.stage,
                        .command_list = sreg.handler->supports_command_list() ? &cmds : nullptr,
                        .source_queue_token = static_cast<uint32_t>(sreg.stage.boundary->token),
                        .scan_count = cnt,
                        .scheduler_snapshot = snapshot};
                    cur_view = sreg.handler->dispatch_queue(ctx);
                    if (!cmds.empty()) { stream << cmds.commit(); }
                    _last_dispatch_stats.extensions[s_i].dispatch_count++;
                    _last_dispatch_stats.extensions[s_i].executed_count += cnt;
                    extension_count += cnt;
                }
                const size_t target_ni = reg.stage.boundary->to_index;
                stream << _resume_kernels[target_ni](
                              cur_view, _ring_slots_buffer, _tails_buffer,
                              make_uint4(0u, 0u, 0u, cnt), args...)
                              .dispatch(cnt);
                _last_dispatch_stats.continuations[target_ni].dispatch_count++;
                _last_dispatch_stats.continuations[target_ni].executed_count += cnt;
                resumed_count += cnt;
                sync_tails();
                return;
            }

            auto cmds = CommandList::create(8u);
            auto ctx = WavefrontCoroExtensionDispatchContext{
                .stream = stream,
                .frame_buffer = dom.frame_buffer.view(),
                .frame_indices = _ext_scratch_indices.view(0u, cnt),
                .frame_count = cnt,
                .frame_capacity = dom.capacity,
                .logical_dispatch_size = dispatch_size,
                .stage = reg.stage,
                .command_list = reg.handler->supports_command_list() ? &cmds : nullptr,
                .source_queue_token = static_cast<uint32_t>(reg.stage.boundary->token),
                .scan_count = cnt,
                .scheduler_snapshot = snapshot};
            BufferView<uint> out_view = reg.handler->dispatch_queue(ctx);
            if (!cmds.empty()) { stream << cmds.commit(); }
            _last_dispatch_stats.extensions[stage_idx].dispatch_count++;
            _last_dispatch_stats.extensions[stage_idx].executed_count += cnt;
            extension_count += cnt;

            const auto &dst_q = _queues[reg.next_queue_id];
            if (reg.handler->supports_filtered_advance()) {
                if (!_advance_ready_flags || _advance_ready_flags.size() < _max_domain_capacity) {
                    _advance_ready_flags = _device->create_buffer<uint>(
                        std::max<size_t>(_max_domain_capacity, 1u));
                }
                auto fcmds = CommandList::create(8u);
                auto fctx = WavefrontCoroAdvanceFilterContext{
                    .stream = stream,
                    .command_list = fcmds,
                    .frame_buffer = dom.frame_buffer.view(),
                    .frame_indices = out_view,
                    .ready_flags = _advance_ready_flags.view(0u, cnt),
                    .frame_count = cnt,
                    .frame_capacity = dom.capacity,
                    .stage = reg.stage};
                reg.handler->encode_advance_filter(fctx);
                fcmds << _enqueue_filtered_shader(
                             out_view, _advance_ready_flags, _ring_slots_buffer, _tails_buffer,
                             make_uint4(dst_q.ring_base, dst_q.ring_cap, dst_q.tail_index, cnt),
                             make_uint4(q.ring_base, q.ring_cap, q.tail_index, cnt))
                             .dispatch(cnt);
                stream << fcmds.commit();
            } else {
                stream << _enqueue_contiguous_shader(
                              out_view, _ring_slots_buffer, _tails_buffer,
                              make_uint4(dst_q.ring_base, dst_q.ring_cap, dst_q.tail_index, cnt))
                              .dispatch(cnt);
            }
            sync_tails();
        };

        auto run_continuation_queue = [&](uint32_t qid) noexcept {
            const auto &q = _queues[qid];
            const size_t ni = q.owner_index;
            const uint32_t cnt = q_count(qid);
            const uint32_t head = pop_queue(qid, cnt);
            stream << _resume_kernels[ni](
                          _ext_scratch_indices, _ring_slots_buffer, _tails_buffer,
                          make_uint4(q.ring_base, q.ring_cap, head, cnt), args...)
                          .dispatch(cnt);
            _last_dispatch_stats.continuations[ni].dispatch_count++;
            _last_dispatch_stats.continuations[ni].executed_count += cnt;
            resumed_count += cnt;
            sync_tails();
        };

        auto run_spawner_admit = [&](size_t se_i, uint32_t admit_cnt) noexcept {
            auto &site = _spawn_sites[se_i];
            const uint32_t sp_head = pop_queue(site.spawner_queue_id, admit_cnt);
            luisa::vector<uint32_t> child_heads(site.child_domains.size(), 0u);
            for (size_t j = 0u; j < site.child_domains.size(); ++j) {
                const uint32_t cfq_id = _domains[site.child_domains[j]].free_queue_id;
                child_heads[j] = pop_queue(cfq_id, admit_cnt);
            }
            if (!child_heads.empty()) {
                stream << _admit_child_heads_buffer.view(0u, child_heads.size())
                              .copy_from(luisa::span{child_heads});
            }
            stream << site.admit_shader(
                          _ring_slots_buffer, _tails_buffer, _spawn_join_counters,
                          _admit_child_heads_buffer, sp_head, admit_cnt)
                          .dispatch(admit_cnt);
            sync_tails();
        };

        auto any_domain_busy = [&]() noexcept {
            for (size_t d = 0u; d < G; ++d) {
                if (q_count(_domains[d].free_queue_id) != _domains[d].capacity) { return true; }
            }
            return false;
        };

        record_queue_peaks();
        while (dispatch_counter < N || any_domain_busy()) {
            ++iteration_count;
            bool progressed = false;

            // 1. Publish ready async batches first.
            for (size_t bi = 0u; bi < in_flight_async.size(); ++bi) {
                const auto &b = in_flight_async[bi];
                auto &reg = _extension_stages[b.stage_idx];
                WavefrontCoroAsyncBatchTicket ticket = b.ticket;
                if (reg.handler->poll_async_ready(ticket)) {
                    publish_async_batch(bi);
                    verify_invariants();
                    progressed = true;
                    break;
                }
            }
            if (progressed) { continue; }

            // 2. Deepest-child-first drain (depth = _max_depth down to 1).
            for (int depth = static_cast<int>(_max_depth); depth >= 1; --depth) {
                const uint32_t ud = static_cast<uint32_t>(depth);
                uint32_t best_q = kInvalidQueue;
                uint32_t best_cnt = 0u;
                for (uint32_t qid = 0u; qid < Q; ++qid) {
                    const auto &q = _queues[qid];
                    if (q.depth != ud) { continue; }
                    if (q.kind != QueueInfo::Kind::node && q.kind != QueueInfo::Kind::extension) {
                        continue;
                    }
                    const uint32_t c = q_count(qid);
                    if (c > best_cnt) {
                        best_cnt = c;
                        best_q = qid;
                    }
                }
                if (best_q != kInvalidQueue) {
                    if (_queues[best_q].kind == QueueInfo::Kind::extension) {
                        run_extension_stage(best_q);
                    } else {
                        run_continuation_queue(best_q);
                    }
                    verify_invariants();
                    progressed = true;
                    break;
                }

                // Admit queued parent spawners whose children run at depth `ud` (parent depth = ud - 1).
                size_t best_se = _spawn_sites.size();
                uint32_t best_admit = 0u;
                for (size_t se_i = 0u; se_i < _spawn_sites.size(); ++se_i) {
                    const auto &site = _spawn_sites[se_i];
                    if (site.depth != ud - 1u) { continue; }
                    uint32_t avail = q_count(site.spawner_queue_id);
                    if (avail == 0u) { continue; }
                    for (uint32_t cd : site.child_domains) {
                        avail = std::min(avail, q_count(_domains[cd].free_queue_id));
                    }
                    if (avail > best_admit) {
                        best_admit = avail;
                        best_se = se_i;
                    }
                }
                if (best_se < _spawn_sites.size()) {
                    run_spawner_admit(best_se, best_admit);
                    verify_invariants();
                    progressed = true;
                    break;
                }
            }
            if (progressed) { continue; }

            // 3. Root depth == 0: check refill threshold vs largest root runnable queue.
            uint32_t root_runnable = 0u;
            uint32_t best_root_q = kInvalidQueue;
            uint32_t best_root_cnt = 0u;
            for (uint32_t qid = 0u; qid < Q; ++qid) {
                const auto &q = _queues[qid];
                if (q.depth != 0u) { continue; }
                if (q.kind != QueueInfo::Kind::node && q.kind != QueueInfo::Kind::extension) {
                    continue;
                }
                const uint32_t c = q_count(qid);
                root_runnable += c;
                if (c > best_root_cnt) {
                    best_root_cnt = c;
                    best_root_q = qid;
                }
            }
            const uint32_t root_fq_id = _domains[0].free_queue_id;
            const uint32_t root_free = q_count(root_fq_id);
            const uint32_t root_busy = _domains[0].capacity - root_free;
            const uint32_t headroom =
                _active_root_capacity > root_busy ? (_active_root_capacity - root_busy) : 0u;
            const uint32_t avail_root = std::min(root_free, headroom);
            const uint32_t remaining_root = N - dispatch_counter;
            if (remaining_root > 0u && avail_root > 0u &&
                (root_runnable == 0u || root_busy < refill_threshold)) {
                const uint32_t gen_cnt = std::min(remaining_root, avail_root);
                const uint32_t fhead = pop_queue(root_fq_id, gen_cnt);
                const auto &fq = _queues[root_fq_id];
                stream << _gen_kernel(
                              _ring_slots_buffer, _tails_buffer,
                              make_uint4(fq.ring_base, fq.ring_cap, fhead, 0u),
                              dispatch_counter, gen_cnt, dispatch_size, args...)
                              .dispatch(gen_cnt);
                _last_dispatch_stats.continuations[0u].dispatch_count++;
                _last_dispatch_stats.continuations[0u].executed_count += gen_cnt;
                dispatch_counter += gen_cnt;
                generated_count += gen_cnt;
                sync_tails();
                verify_invariants();
                continue;
            }

            if (best_root_q != kInvalidQueue) {
                if (_queues[best_root_q].kind == QueueInfo::Kind::extension) {
                    run_extension_stage(best_root_q);
                } else {
                    run_continuation_queue(best_root_q);
                }
                verify_invariants();
                continue;
            }

            // 4. Wait on any pending async extension batch if nothing synchronous is runnable.
            if (!in_flight_async.empty()) {
                for (size_t bi = 0u; bi < in_flight_async.size(); ++bi) {
                    auto &reg = _extension_stages[in_flight_async[bi].stage_idx];
                    WavefrontCoroAsyncBatchTicket ticket = in_flight_async[bi].ticket;
                    if (reg.handler->wait_async_any(ticket)) {
                        publish_async_batch(bi);
                        verify_invariants();
                        progressed = true;
                        break;
                    }
                }
                if (progressed) { continue; }
            }

            for (size_t d = 0u; d < G; ++d) {
                const uint32_t fc = q_count(_domains[d].free_queue_id);
                if (fc != _domains[d].capacity) {
                    LUISA_WARNING("Stall domain {}: depth={}, free={}/{}",
                                  d, _domains[d].depth, fc, _domains[d].capacity);
                }
            }
            for (size_t qid = 0u; qid < Q; ++qid) {
                const auto &q = _queues[qid];
                if (q.kind == QueueInfo::Kind::free_pool) { continue; }
                const uint32_t c = q_count(static_cast<uint32_t>(qid));
                if (c != 0u) {
                    LUISA_WARNING("Stall queue {}: kind={}, dom={}, depth={}, owner={}, count={}",
                                  qid, static_cast<uint>(q.kind), q.domain_id, q.depth, q.owner_index, c);
                }
            }
            if (_total_join_counter_slots != 0u) {
                luisa::vector<uint32_t> jc_snap(_total_join_counter_slots, 0u);
                stream << _spawn_join_counters.copy_to(luisa::span{jc_snap}) << synchronize();
                for (const auto &site : _spawn_sites) {
                    if (!site.needs_join_counter) { continue; }
                    for (uint32_t s = 0u; s < _domains[site.parent_domain_id].capacity; ++s) {
                        uint32_t v = jc_snap[site.join_counter_offset + s];
                        if (v != 0u) {
                            LUISA_WARNING("Stall join_counter: site={} dom={} slot={} val={}",
                                          site.site_index, site.parent_domain_id, s, v);
                        }
                    }
                }
            }
            LUISA_ERROR_WITH_LOCATION(
                "WavefrontSpawnScheduler stalled at iteration {} (dispatched={}/{}).",
                iteration_count, dispatch_counter, N);
        }

        if (report_stats) {
            const auto t1 = std::chrono::steady_clock::now();
            _last_dispatch_stats.collected = true;
            _last_dispatch_stats.iteration_count = iteration_count;
            _last_dispatch_stats.generated_count = generated_count;
            _last_dispatch_stats.resumed_count = resumed_count;
            _last_dispatch_stats.extension_count = extension_count;
            _last_dispatch_stats.max_active_count = max_active_count;
            _last_dispatch_stats.elapsed_ms =
                std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
    }

    [[nodiscard]] const CoroFrameStorageLayout &domain_frame_layout(size_t domain_id) const noexcept {
        LUISA_ASSERT(domain_id < _domains.size(),
                     "Coroutine domain {} out of range (count {}).",
                     domain_id, _domains.size());
        return _domains[domain_id].layout;
    }

    [[nodiscard]] const CoroFrameIOPlan &domain_io_plan(size_t domain_id) const noexcept {
        LUISA_ASSERT(domain_id < _domains.size(),
                     "Coroutine domain {} out of range (count {}).",
                     domain_id, _domains.size());
        return _domains[domain_id].io_plan;
    }

    [[nodiscard]] uint32_t active_frame_capacity() const noexcept {
        return _active_root_capacity;
    }

    [[nodiscard]] luisa::span<const uint64_t> shader_structure_hashes() const noexcept {
        return {_shader_structure_hashes.data(), _shader_structure_hashes.size()};
    }

    [[nodiscard]] luisa::span<const ShaderInfo> shader_infos() const noexcept {
        return {_shader_infos.data(), _shader_infos.size()};
    }

    [[nodiscard]] const DispatchStats &last_dispatch_stats() const noexcept {
        return _last_dispatch_stats;
    }
};

}// namespace luisa::compute::coro::detail
