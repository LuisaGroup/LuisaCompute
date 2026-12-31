//
// Out-of-line multi-domain ($await / $async) side-domain compilation and step
// execution methods of WavefrontCoroScheduler. Domain 0 always runs on
// WavefrontCoroScheduler's full production pipeline; child domains (1..G)
// execute through these side-domain ring queues and synchronize back into
// domain 0's frame buffer and incremental queue counters.
//

#pragma once

#include <luisa/core/logging.h>

namespace luisa::compute::coro {

template<typename... Args>
const Expression *WavefrontCoroScheduler<Args...>::_read_physical_field_expr(
    const Expr<ByteBuffer> &buffer,
    const Expr<uint> &frame_index,
    const Expr<uint> &capacity,
    const CoroFrameDesc &desc,
    const CoroFrameStorageLayout &layout,
    bool soa,
    size_t field_index,
    bool is_volatile) noexcept {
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

template<typename... Args>
void WavefrontCoroScheduler<Args...>::_write_physical_field_expr(
    const Expr<ByteBuffer> &buffer,
    const Expr<uint> &frame_index,
    const Expr<uint> &capacity,
    const CoroFrameStorageLayout &layout,
    bool soa,
    size_t field_index,
    const Expression *value_expr,
    bool is_volatile) noexcept {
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

template<typename... Args>
void WavefrontCoroScheduler<Args...>::_emit_side_enqueue(
    const Expr<Buffer<uint>> &rings,
    const Expr<Buffer<uint>> &tails,
    const detail::WavefrontSideQueueInfo &q,
    const Expr<uint> &slot) noexcept {
    auto pos = tails.atomic(q.tail_index).fetch_add(1u);
    rings.write(q.ring_base + (pos % q.ring_cap), slot);
}

template<typename... Args>
UInt WavefrontCoroScheduler<Args...>::_resolve_ancestor_slot(
    luisa::span<const size_t> hop_domains,
    const UInt &base_slot,
    const luisa::unordered_map<size_t, Expr<ByteBuffer>> &buf_exprs,
    luisa::unordered_map<size_t, UInt> &cached_slots) const noexcept {
    UInt cur = def(base_slot);
    for (size_t hd : hop_domains) {
        const size_t target_anc = _md_plan.domains[hd].parent_domain_id;
        auto [it, inserted] = cached_slots.try_emplace(target_anc, def(0u));
        if (inserted) {
            const auto &hd_dom = _md_plan.domains[hd];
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

template<typename... Args>
void WavefrontCoroScheduler<Args...>::_compile_side_domain_shaders(
    Device &device,
    const Coro &coro,
    luisa::vector<luisa::move_only_function<void()>> &pending_compilations) noexcept {
    const auto &graph = coro.graph();
    const size_t G = _md_plan.domains.size();
    const size_t total_nodes = graph.node_count();
    const bool soa = _config.global_memory_soa;
    const bool incremental = _config.incremental_continuation_counts;
    const bool has_side_ext = !_side_extension_stages.empty();

    auto enqueue_compile = [&]<typename ShaderT, typename KernelT>(
                               ShaderT &slot, KernelT &&kernel,
                               ShaderOption option, luisa::string stage) {
        if (kernel.function()->name().empty()) {
            kernel.function()->set_name(stage);
        }
        if (_config.shader_compile_threads <= 1u) {
            slot = _compile_shader(
                device, kernel, std::move(option), std::move(stage));
        } else {
            auto structural_hash = kernel.function()->function().hash();
            _shader_structure_hashes.emplace_back(structural_hash);
            _shader_infos.emplace_back(WavefrontCoroShaderInfo{
                .stage = stage, .structural_hash = structural_hash});
            pending_compilations.emplace_back(
                [&device, &slot,
                 kernel = std::forward<KernelT>(kernel),
                 option = std::move(option),
                 stage = std::move(stage)]() mutable {
                    slot = detail::coro_scheduler_label_shader(
                        device.compile(kernel, std::move(option)), stage);
                });
        }
    };

    auto domain_buf_ptr = [&](size_t d) noexcept -> ByteBuffer * {
        return d == 0u ? &_frame_buffer : &_side_frame_buffers[d];
    };

    // 1. Utility shaders: init side free pools + join counters, init d0 reloc,
    //    remap direct joined child parent_slot after domain-0 compaction.
    {
        luisa::vector<uint32_t> free_bases;
        luisa::vector<uint32_t> free_caps;
        free_bases.reserve(G > 1u ? G - 1u : 0u);
        free_caps.reserve(G > 1u ? G - 1u : 0u);
        for (size_t d = 1u; d < G; ++d) {
            const auto &fq = _md_plan.side_queues[_md_plan.domains[d].free_queue_id];
            free_bases.emplace_back(fq.ring_base);
            free_caps.emplace_back(fq.capacity);
        }
        Kernel1D init_k = [free_bases = std::move(free_bases),
                           free_caps = std::move(free_caps),
                           total_jc = _md_plan.total_join_counter_slots](
                              BufferUInt rings, BufferUInt join_counters) noexcept {
            auto x = dispatch_x();
            $if (x < total_jc) {
                join_counters.write(x, 0u);
            };
            for (size_t i = 0u; i < free_bases.size(); ++i) {
                $if (x < free_caps[i]) {
                    rings.write(free_bases[i] + x, x);
                };
            }
        };
        enqueue_compile(
            _side_init_shader, std::move(init_k),
            detail::coro_scheduler_shader_option(_config.shader_option, "wavefront_side_init"),
            "wavefront_side_init");

        Kernel1D init_reloc_k = [](BufferUInt reloc, UInt n) noexcept {
            auto x = dispatch_x();
            $if (x < n) { reloc.write(x, x); };
        };
        enqueue_compile(
            _d0_init_reloc_shader, std::move(init_reloc_k),
            detail::coro_scheduler_shader_option(_config.shader_option, "wavefront_d0_init_reloc"),
            "wavefront_d0_init_reloc");

        _d0_remap_child_ps_shaders.resize(G);
        for (uint32_t cd : _md_plan.d0_direct_joined_children) {
            const auto &cdom = _md_plan.domains[cd];
            const size_t ps_field = *cdom.parent_slot_field;
            auto *cbuf_ptr = domain_buf_ptr(cd);
            Kernel1D remap_k = [cbuf_ptr, cap = cdom.capacity, desc = cdom.frame_desc,
                                layout = cdom.layout, soa, ps_field](
                                   BufferUInt reloc, UInt scan_count) noexcept {
                auto x = dispatch_x();
                $if (x >= cap) { $return(); };
                auto cbuf = Expr<ByteBuffer>{*cbuf_ptr};
                auto *ps_expr = _read_physical_field_expr(
                    cbuf, x, cap, desc, layout, soa, ps_field);
                UInt ps = Expr<uint>{ps_expr};
                $if (ps < scan_count) {
                    auto new_ps = reloc.read(ps);
                    $if (new_ps != ps) {
                        _write_physical_field_expr(
                            cbuf, x, cap, layout, soa, ps_field,
                            luisa::compute::detail::extract_expression(new_ps));
                    };
                };
            };
            enqueue_compile(
                _d0_remap_child_ps_shaders[cd], std::move(remap_k),
                detail::coro_scheduler_shader_option(
                    _config.shader_option, luisa::format("wavefront_remap_ps_{}", cd)),
                luisa::format("wavefront_remap_ps_{}", cd));
        }

        if (has_side_ext) {
            Kernel1D unwrap_k = [](BufferUInt rings, BufferUInt dst, UInt4 src_desc) noexcept {
                auto x = dispatch_x();
                $if (x >= src_desc.w) { $return(); };
                auto rcap = compute::max(src_desc.y, 1u);
                auto slot = rings.read(src_desc.x + ((src_desc.z + x) % rcap));
                dst.write(x, slot);
            };
            enqueue_compile(
                _side_unwrap_ring_shader, std::move(unwrap_k),
                detail::coro_scheduler_shader_option(_config.shader_option, "wavefront_side_unwrap"),
                "wavefront_side_unwrap");

            Kernel1D enq_k = [](BufferUInt src, BufferUInt rings, BufferUInt tails,
                                UInt4 dst_desc) noexcept {
                auto x = dispatch_x();
                $if (x >= dst_desc.w) { $return(); };
                auto slot = src.read(x);
                auto pos = tails.atomic(dst_desc.z).fetch_add(1u);
                rings.write(dst_desc.x + (pos % compute::max(dst_desc.y, 1u)), slot);
            };
            enqueue_compile(
                _side_enqueue_contiguous_shader, std::move(enq_k),
                detail::coro_scheduler_shader_option(_config.shader_option, "wavefront_side_enqueue"),
                "wavefront_side_enqueue");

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
                _side_enqueue_filtered_shader, std::move(enq_filt_k),
                detail::coro_scheduler_shader_option(_config.shader_option, "wavefront_side_enqueue_filtered"),
                "wavefront_side_enqueue_filtered");
        }
    }

    // 2. Per-SpawnEdge admit & domain-0 join-arrive shaders.
    const size_t num_sites = _md_plan.spawn_sites.size();
    _d0_admit_shaders.resize(num_sites);
    _d0_join_arrive_shaders.resize(num_sites);
    _side_admit_shaders.resize(num_sites);

    auto *resume_count_buffer = &_resume_count;
    auto *d0_frame_buffer = &_frame_buffer;

    for (size_t se_i = 0u; se_i < num_sites; ++se_i) {
        const auto &se = graph.spawn_edge(se_i);
        const auto &site = _md_plan.spawn_sites[se_i];
        const size_t pd = site.parent_domain_id;
        const luisa::string s_name = luisa::format("site_{}", se_i);

        luisa::unordered_map<size_t, ByteBuffer *> needed_bufs;
        needed_bufs.emplace(pd, domain_buf_ptr(pd));
        luisa::vector<luisa::vector<detail::WavefrontResolvedField>> resolved_seeds(se.jobs.size());
        luisa::vector<luisa::vector<std::pair<size_t, detail::WavefrontResolvedField>>> resolved_copied_shared(se.jobs.size());

        for (size_t j = 0u; j < se.jobs.size(); ++j) {
            const auto &jg = se.jobs[j];
            const size_t cd = jg.child_domain_id;
            needed_bufs.emplace(cd, domain_buf_ptr(cd));
            resolved_seeds[j].reserve(jg.seed_mappings.size());
            for (const auto &m : jg.seed_mappings) {
                auto rf = detail::wavefront_multidomain_resolve_field(_md_plan, graph, pd, m.parent_field_index, soa);
                needed_bufs.emplace(rf.domain_id, domain_buf_ptr(rf.domain_id));
                for (size_t hd : rf.hop_domains) {
                    needed_bufs.emplace(hd, domain_buf_ptr(hd));
                    const size_t anc = _md_plan.domains[hd].parent_domain_id;
                    needed_bufs.emplace(anc, domain_buf_ptr(anc));
                }
                resolved_seeds[j].emplace_back(std::move(rf));
            }
            for (const auto &m : jg.shared_read_mappings) {
                if (!detail::wavefront_multidomain_is_field_omitted(_md_plan, cd, m.child_field_index, soa)) {
                    auto rf = detail::wavefront_multidomain_resolve_field(_md_plan, graph, pd, m.parent_field_index, soa);
                    needed_bufs.emplace(rf.domain_id, domain_buf_ptr(rf.domain_id));
                    for (size_t hd : rf.hop_domains) {
                        needed_bufs.emplace(hd, domain_buf_ptr(hd));
                        const size_t anc = _md_plan.domains[hd].parent_domain_id;
                        needed_bufs.emplace(anc, domain_buf_ptr(anc));
                    }
                    resolved_copied_shared[j].emplace_back(m.child_field_index, std::move(rf));
                }
            }
        }

        auto emit_spawn_children_body =
            [this, &se, &site, pd, soa](
                const UInt &x,
                const UInt &parent_slot,
                const Expr<Buffer<uint>> &rings,
                const Expr<Buffer<uint>> &tails,
                const Expr<Buffer<uint>> &join_counters,
                const Expr<Buffer<uint>> &child_heads,
                const luisa::unordered_map<size_t, Expr<ByteBuffer>> &buf_exprs,
                const luisa::vector<luisa::vector<detail::WavefrontResolvedField>> &r_seeds,
                const luisa::vector<luisa::vector<std::pair<size_t, detail::WavefrontResolvedField>>> &r_shared) noexcept {
                join_counters.write(site.join_counter_offset + parent_slot, site.initial_join_count);
                const auto &pdom = _md_plan.domains[pd];
                const auto &pbuf = buf_exprs.at(pd);
                luisa::unordered_map<size_t, UInt> cached_anc_slots;

                auto copy_resolved_field = [&](size_t target_cd, const UInt &child_slot,
                                               size_t child_field_idx,
                                               const detail::WavefrontResolvedField &rf) {
                    const auto &cdom = _md_plan.domains[target_cd];
                    const auto &anc_dom = _md_plan.domains[rf.domain_id];
                    LUISA_ASSERT(anc_dom.frame_desc.frame_field_type(rf.field_index) ==
                                     cdom.frame_desc.frame_field_type(child_field_idx),
                                 "Spawn mapping field type mismatch.");
                    UInt src_slot = rf.hop_domains.empty() ?
                                        parent_slot :
                                        _resolve_ancestor_slot(
                                            rf.hop_domains, parent_slot, buf_exprs, cached_anc_slots);
                    auto *val = _read_physical_field_expr(
                        buf_exprs.at(rf.domain_id), src_slot, anc_dom.capacity, anc_dom.frame_desc,
                        anc_dom.layout, soa, rf.field_index);
                    _write_physical_field_expr(
                        buf_exprs.at(target_cd), child_slot, cdom.capacity, cdom.layout,
                        soa, child_field_idx, val);
                };

                for (size_t j = 0u; j < se.jobs.size(); ++j) {
                    const auto &jg = se.jobs[j];
                    const size_t cd = jg.child_domain_id;
                    const auto &cdom = _md_plan.domains[cd];
                    const auto &cbuf = buf_exprs.at(cd);
                    const auto &cfq = _md_plan.side_queues[cdom.free_queue_id];
                    auto chead = child_heads.read(static_cast<uint>(j));
                    auto child_slot = rings.read(cfq.ring_base + ((chead + x) % cfq.ring_cap));

                    for (size_t r = 0u; r < CoroFrameDesc::reserved_field_count - 1u; ++r) {
                        if (cdom.needed_reserved[r]) {
                            auto *rval = _read_physical_field_expr(
                                pbuf, parent_slot, pdom.capacity, pdom.frame_desc, pdom.layout, soa, r);
                            _write_physical_field_expr(
                                cbuf, child_slot, cdom.capacity, cdom.layout, soa, r, rval);
                        }
                    }
                    const size_t ps_field = *cdom.parent_slot_field;
                    _write_physical_field_expr(
                        cbuf, child_slot, cdom.capacity, cdom.layout, soa, ps_field,
                        luisa::compute::detail::extract_expression(parent_slot));
                    for (size_t mi = 0u; mi < jg.seed_mappings.size(); ++mi) {
                        copy_resolved_field(cd, child_slot, jg.seed_mappings[mi].child_field_index,
                                            r_seeds[j][mi]);
                    }
                    for (const auto &[cf, rf] : r_shared[j]) {
                        copy_resolved_field(cd, child_slot, cf, rf);
                    }
                    const auto &centry_q = _md_plan.side_queues[cdom.admission_queue_id];
                    _emit_side_enqueue(rings, tails, centry_q, child_slot);
                }
            };

        if (pd == 0u) {
            const uint target_tok = site.d0_after_admit_token();
            Kernel1D d0_admit_k =
                [emit_spawn_children_body,
                 needed_bufs = std::move(needed_bufs),
                 resolved_seeds = std::move(resolved_seeds),
                 resolved_copied_shared = std::move(resolved_copied_shared),
                 d0_frame_buffer, resume_count_buffer,
                 layout0 = _frame_layout, soa, incremental,
                 admit_tok = site.d0_admit_token, target_tok](
                    UInt d0_cap, BufferUInt d0_indices, UInt d0_index_off,
                    BufferUInt side_rings, BufferUInt side_tails,
                    BufferUInt join_counters, BufferUInt child_heads,
                    UInt batch) noexcept {
                    auto x = dispatch_x();
                    $if (x >= batch) { $return(); };
                    luisa::unordered_map<size_t, Expr<ByteBuffer>> buf_exprs;
                    for (auto [di, bptr] : needed_bufs) {
                        buf_exprs.emplace(di, Expr<ByteBuffer>{*bptr});
                    }
                    auto parent_slot = d0_indices.read(d0_index_off + x);
                    emit_spawn_children_body(
                        x, parent_slot, side_rings, side_tails, join_counters,
                        child_heads, buf_exprs, resolved_seeds, resolved_copied_shared);
                    coro_frame_write_field(
                        Expr<ByteBuffer>{*d0_frame_buffer}, parent_slot, d0_cap,
                        layout0, soa, 6u, target_tok);
                    if (incremental) {
                        $if (x == 0u) {
                            auto rc = Expr<Buffer<uint>>{*resume_count_buffer};
                            rc.atomic(admit_tok).fetch_sub(batch);
                            rc.atomic(target_tok).fetch_add(batch);
                        };
                    }
                };
            enqueue_compile(
                _d0_admit_shaders[se_i], std::move(d0_admit_k),
                detail::coro_scheduler_shader_option(
                    _config.shader_option, luisa::format("wavefront_spawn_admit_{}", se_i)),
                luisa::format("wavefront_spawn_admit_{}/{}", se_i, s_name));

            if (site.has_stolen_job) {
                Kernel1D d0_join_arrive_k =
                    [d0_frame_buffer, resume_count_buffer,
                     layout0 = _frame_layout, soa, incremental,
                     jc_off = site.join_counter_offset,
                     arrive_tok = site.d0_join_arrive_token,
                     wait_tok = site.d0_join_wait_token,
                     after_tok = static_cast<uint>(site.after_spawn_node_index)](
                        UInt d0_cap, BufferUInt d0_indices, UInt d0_index_off,
                        BufferUInt join_counters, UInt count) noexcept {
                        auto x = dispatch_x();
                        $if (x >= count) { $return(); };
                        auto slot = d0_indices.read(d0_index_off + x);
                        auto old = join_counters.atomic(jc_off + slot).fetch_sub(1u);
                        auto next_tok = select(wait_tok, after_tok, old == 1u);
                        coro_frame_write_field(
                            Expr<ByteBuffer>{*d0_frame_buffer}, slot, d0_cap,
                            layout0, soa, 6u, next_tok);
                        if (incremental) {
                            auto rc = Expr<Buffer<uint>>{*resume_count_buffer};
                            $if (x == 0u) {
                                rc.atomic(arrive_tok).fetch_sub(count);
                            };
                            rc.atomic(next_tok).fetch_add(1u);
                        }
                    };
                enqueue_compile(
                    _d0_join_arrive_shaders[se_i], std::move(d0_join_arrive_k),
                    detail::coro_scheduler_shader_option(
                        _config.shader_option, luisa::format("wavefront_spawn_join_arrive_{}", se_i)),
                    luisa::format("wavefront_spawn_join_arrive_{}/{}", se_i, s_name));
            }
        } else {
            const auto &sp_q = _md_plan.side_queues[site.side_spawner_queue_id];
            Kernel1D side_admit_k =
                [this, &site, sp_q, emit_spawn_children_body,
                 needed_bufs = std::move(needed_bufs),
                 resolved_seeds = std::move(resolved_seeds),
                 resolved_copied_shared = std::move(resolved_copied_shared)](
                    BufferUInt rings, BufferUInt tails,
                    BufferUInt join_counters, BufferUInt child_heads,
                    UInt spawner_head, UInt count) noexcept {
                    auto x = dispatch_x();
                    $if (x >= count) { $return(); };
                    luisa::unordered_map<size_t, Expr<ByteBuffer>> buf_exprs;
                    for (auto [di, bptr] : needed_bufs) {
                        buf_exprs.emplace(di, Expr<ByteBuffer>{*bptr});
                    }
                    auto parent_slot = rings.read(sp_q.ring_base + ((spawner_head + x) % sp_q.ring_cap));
                    emit_spawn_children_body(
                        x, parent_slot, rings, tails, join_counters,
                        child_heads, buf_exprs, resolved_seeds, resolved_copied_shared);
                    if (site.has_stolen_job) {
                        const auto &st_q = _md_plan.side_queues[_md_plan.nodes[*site.stolen_entry_node_index].side_queue_id];
                        _emit_side_enqueue(rings, tails, st_q, parent_slot);
                    }
                };
            enqueue_compile(
                _side_admit_shaders[se_i], std::move(side_admit_k),
                detail::coro_scheduler_shader_option(
                    _config.shader_option, luisa::format("wavefront_spawn_admit_{}", se_i)),
                luisa::format("wavefront_spawn_admit_{}/{}", se_i, s_name));
        }
    }

    // 3. Runnable side-domain continuation kernels (domain_id >= 1).
    _side_resume_kernels.resize(total_nodes);
    for (size_t ni = _md_plan.domain0_node_count; ni < total_nodes; ++ni) {
        if (!_md_plan.nodes[ni].is_runnable) { continue; }
        auto cont_sub = coro[ni];
        if (!cont_sub) { continue; }
        const size_t d = _md_plan.nodes[ni].domain_id;
        LUISA_ASSERT(d >= 1u, "Side resume kernel expected domain_id >= 1.");
        const auto &dom = _md_plan.domains[d];
        const auto &desc = dom.frame_desc;
        const auto &gn = graph.node(ni);

        luisa::vector<size_t> local_inputs;
        luisa::vector<std::pair<size_t, detail::WavefrontResolvedField>> ancestor_inputs;
        luisa::unordered_map<size_t, ByteBuffer *> needed_bufs;
        needed_bufs.emplace(d, domain_buf_ptr(d));

        for (size_t f : dom.io_plan.input_fields[ni]) {
            if (detail::wavefront_multidomain_is_field_omitted(_md_plan, d, f, soa)) {
                auto rf = detail::wavefront_multidomain_resolve_field(_md_plan, graph, d, f, soa);
                needed_bufs.emplace(rf.domain_id, domain_buf_ptr(rf.domain_id));
                for (size_t hd : rf.hop_domains) {
                    needed_bufs.emplace(hd, domain_buf_ptr(hd));
                    const size_t anc = _md_plan.domains[hd].parent_domain_id;
                    needed_bufs.emplace(anc, domain_buf_ptr(anc));
                }
                ancestor_inputs.emplace_back(f, std::move(rf));
            } else {
                local_inputs.emplace_back(f);
            }
        }
        const CoroGraph::JoinEdge *owner_je =
            dom.owner_join_edge_idx < graph.join_edge_count() ?
                &graph.join_edge(dom.owner_join_edge_idx) :
                nullptr;
        const bool can_exit_join =
            owner_je != nullptr &&
            std::find(gn.targets.begin(), gn.targets.end(),
                      owner_je->child_exit_node_index) != gn.targets.end();
        if (can_exit_join) {
            needed_bufs.emplace(owner_je->parent_domain_id,
                                domain_buf_ptr(owner_je->parent_domain_id));
        }

        auto option = detail::coro_scheduler_shader_option(
            _config.shader_option, luisa::format("wavefront_resume_{}", ni));
        for (const auto &[name, limit] : _config.continuation_register_limits) {
            if (name == gn.name && limit != 0u) {
                LUISA_ASSERT(limit <= 255u, "Invalid register limit for '{}'.", name);
                option.max_registers = limit;
                break;
            }
        }

        auto *join_counters_ptr = &_spawn_join_counters;
        auto *side_ext_route_ptr = &_side_ext_route_buffer;
        Kernel1D k_side =
            [this, &coro, &graph, &dom, &desc, &gn, ni, d, soa, incremental,
             has_side_ext, total_nodes, owner_je, can_exit_join,
             resume_count_buffer, join_counters_ptr, side_ext_route_ptr,
             local_inputs = std::move(local_inputs),
             ancestor_inputs = std::move(ancestor_inputs),
             needed_bufs = std::move(needed_bufs),
             exec_bs = _md_plan.nodes[ni].block_size](
                BufferUInt external_indices, BufferUInt rings,
                BufferUInt tails, UInt4 index_desc,
                Var<Args>... k_args) noexcept {
                set_block_size(exec_bs);
                auto x = dispatch_x();
                $if (x >= index_desc.w) { $return(); };

                auto slot = def(0u);
                $if (index_desc.y != 0u) {
                    auto rcap = compute::max(index_desc.y, 1u);
                    slot = rings.read(index_desc.x + ((index_desc.z + x) % rcap));
                } $else {
                    slot = external_indices.read(index_desc.x + x);
                };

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
                        const auto &anc_dom = _md_plan.domains[rf.domain_id];
                        const Type *ftype = desc.frame_field_type(child_f);
                        LUISA_ASSERT(anc_dom.frame_desc.frame_field_type(rf.field_index) == ftype,
                                     "Ancestor shared_read field type mismatch.");
                        UInt anc_slot = _resolve_ancestor_slot(
                            rf.hop_domains, slot, buf_exprs, cached_anc_slots);
                        auto *val_expr = _read_physical_field_expr(
                            buf_exprs.at(rf.domain_id), anc_slot, anc_dom.capacity,
                            anc_dom.frame_desc, anc_dom.layout, soa, rf.field_index);
                        auto *member = fb->member(ftype, frame.expression(), child_f);
                        fb->assign(member, val_expr);
                    }
                }

                frame.target_token = CoroFrame::TERMINAL_TOKEN;
                coro[ni](frame, k_args...);

                auto join_counters = Expr<Buffer<uint>>{*join_counters_ptr};
                const auto &free_q = _md_plan.side_queues[dom.free_queue_id];
                auto raw_next = def(frame.target_token);
                auto handled = def(false);

                // 1. Termination returns slot to owning child domain's free pool.
                $if (frame.is_terminated()) {
                    _emit_side_enqueue(rings, tails, free_q, slot);
                    handled = true;
                };

                // 2. Joined child exit: write disjoint writebacks into parent,
                //    free child slot, decrement parent join counter, wake parent if last.
                if (can_exit_join) {
                    const auto &je = *owner_je;
                    const size_t pd = je.parent_domain_id;
                    const auto &pdom = _md_plan.domains[pd];
                    const auto &pbuf = buf_exprs.at(pd);
                    const auto &site = _md_plan.spawn_sites[dom.owner_spawn_edge_idx];
                    const uint32_t exit_tok = static_cast<uint32_t>(je.child_exit_token);
                    $if ((!handled) & (raw_next == exit_tok)) {
                        auto *fb = luisa::compute::detail::FunctionBuilder::current();
                        const size_t ps_field = *dom.parent_slot_field;
                        auto *ps_expr = _read_physical_field_expr(
                            dom_buf, slot, dom.capacity, desc, dom.layout, soa, ps_field);
                        UInt parent_slot = Expr<uint>{ps_expr};
                        for (const auto &wb : je.writeback_mappings) {
                            const Type *wb_type = desc.frame_field_type(wb.child_field_index);
                            LUISA_ASSERT(wb_type == pdom.frame_desc.frame_field_type(wb.parent_field_index),
                                         "JoinEdge writeback field type mismatch.");
                            const Expression *val_expr = fb->member(
                                wb_type, frame.expression(), wb.child_field_index);
                            _write_physical_field_expr(
                                pbuf, parent_slot, pdom.capacity, pdom.layout, soa,
                                wb.parent_field_index, val_expr);
                        }
                        _emit_side_enqueue(rings, tails, free_q, slot);
                        auto old = join_counters.atomic(site.join_counter_offset + parent_slot).fetch_sub(1u);
                        $if (old == 1u) {
                            if (pd == 0u) {
                                const uint after_tok = static_cast<uint>(je.after_spawn_node_index);
                                coro_frame_write_field(
                                    pbuf, parent_slot, pdom.capacity, pdom.layout, soa, 6u, after_tok);
                                if (incremental) {
                                    auto rc = Expr<Buffer<uint>>{*resume_count_buffer};
                                    rc.atomic(site.d0_join_wait_token).fetch_sub(1u);
                                    rc.atomic(after_tok).fetch_add(1u);
                                }
                            } else {
                                const auto &after_q = _md_plan.side_queues[_md_plan.nodes[je.after_spawn_node_index].side_queue_id];
                                _emit_side_enqueue(rings, tails, after_q, parent_slot);
                            }
                        };
                        handled = true;
                    };
                }

                // 3. Nested $await admit inside child domain.
                for (const auto &site : _md_plan.spawn_sites) {
                    if (site.parent_domain_id != d) { continue; }
                    const size_t admit_target = site.has_stolen_job ?
                                                    *site.stolen_entry_node_index :
                                                    site.after_spawn_node_index;
                    if (std::find(gn.targets.begin(), gn.targets.end(), admit_target) == gn.targets.end()) {
                        continue;
                    }
                    auto store_fields = detail::wavefront_multidomain_filter_store_fields(
                        _md_plan, d, soa, dom.io_plan.transition_output_fields[ni][admit_target]);
                    const auto &sp_q = _md_plan.side_queues[site.side_spawner_queue_id];
                    $if ((!handled) & (raw_next == site.spawn_token)) {
                        if (!store_fields.empty()) {
                            coro_frame_store(
                                dom_buf, slot, dom.capacity, frame, dom.layout, soa,
                                luisa::span{store_fields}, false, false);
                        }
                        _emit_side_enqueue(rings, tails, sp_q, slot);
                        handled = true;
                    };
                }

                // 4. Nested stolen-job join inside child domain.
                for (const auto &site : _md_plan.spawn_sites) {
                    if (site.parent_domain_id != d || !site.has_stolen_job) { continue; }
                    if (std::find(gn.targets.begin(), gn.targets.end(), site.after_spawn_node_index) == gn.targets.end()) {
                        continue;
                    }
                    auto store_fields = detail::wavefront_multidomain_filter_store_fields(
                        _md_plan, d, soa,
                        dom.io_plan.transition_output_fields[ni][site.after_spawn_node_index],
                        site.sibling_wb_parent_fields);
                    const auto &after_q = _md_plan.side_queues[_md_plan.nodes[site.after_spawn_node_index].side_queue_id];
                    $if ((!handled) & (raw_next == site.join_token)) {
                        if (!store_fields.empty()) {
                            coro_frame_store(
                                dom_buf, slot, dom.capacity, frame, dom.layout, soa,
                                luisa::span{store_fields}, false, false);
                        }
                        auto old = join_counters.atomic(site.join_counter_offset + slot).fetch_sub(1u);
                        $if (old == 1u) {
                            _emit_side_enqueue(rings, tails, after_q, slot);
                        };
                        handled = true;
                    };
                }

                // 5. Side-domain user CoroSuspendExtension boundaries.
                if (has_side_ext && ni < _side_extension_routes.size() && !_side_extension_routes[ni].empty()) {
                    luisa::vector<uint32_t> dom_ext_queues;
                    for (const auto &reg : _side_extension_stages) {
                        if (reg.domain_id == d) { dom_ext_queues.emplace_back(reg.queue_id); }
                    }
                    auto route_table = Expr<Buffer<uint>>{*side_ext_route_ptr};
                    for (const auto &route : _side_extension_routes[ni]) {
                        $if ((!handled) & (raw_next == route.token)) {
                            auto stage_q = route_table.read(route.boundary_index);
                            $if (stage_q != detail::kWavefrontInvalidQueue) {
                                if (!route.source_store_fields.empty()) {
                                    coro_frame_store(
                                        dom_buf, slot, dom.capacity, frame, dom.layout, soa,
                                        luisa::span{route.source_store_fields}, false, false);
                                }
                                if (dom_ext_queues.size() == 1u) {
                                    _emit_side_enqueue(rings, tails, _md_plan.side_queues[dom_ext_queues.front()], slot);
                                } else if (!dom_ext_queues.empty()) {
                                    auto sw = switch_(stage_q);
                                    for (uint32_t qid : dom_ext_queues) {
                                        sw = std::move(sw).case_(qid, [&, qid] {
                                            _emit_side_enqueue(rings, tails, _md_plan.side_queues[qid], slot);
                                        });
                                    }
                                    std::move(sw).default_([] {});
                                }
                                handled = true;
                            };
                        };
                    }
                }

                // 6. Intra-domain continuation transitions.
                for (size_t target_ni : gn.targets) {
                    if (target_ni >= total_nodes || !_md_plan.nodes[target_ni].is_runnable ||
                        _md_plan.nodes[target_ni].domain_id != d) {
                        continue;
                    }
                    const uint32_t target_tok = static_cast<uint32_t>(coro.trigger_token(target_ni));
                    bool skip_as_spawn_or_join = false;
                    for (const auto &site : _md_plan.spawn_sites) {
                        if (site.parent_domain_id != d) { continue; }
                        const size_t admit_target = site.has_stolen_job ?
                                                        *site.stolen_entry_node_index :
                                                        site.after_spawn_node_index;
                        if (target_ni == admit_target && site.spawn_token == target_tok) {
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

                    auto store_fields = detail::wavefront_multidomain_filter_store_fields(
                        _md_plan, d, soa, dom.io_plan.transition_output_fields[ni][target_ni]);
                    const auto &target_q = _md_plan.side_queues[_md_plan.nodes[target_ni].side_queue_id];
                    $if ((!handled) & (raw_next == target_tok)) {
                        if (!store_fields.empty()) {
                            coro_frame_store(
                                dom_buf, slot, dom.capacity, frame, dom.layout, soa,
                                luisa::span{store_fields}, false, false);
                        }
                        _emit_side_enqueue(rings, tails, target_q, slot);
                        handled = true;
                    };
                }
            };
        enqueue_compile(
            _side_resume_kernels[ni], std::move(k_side), std::move(option),
            luisa::format("wavefront_resume_{}/{}", ni, gn.name));
    }
}

template<typename... Args>
void WavefrontCoroScheduler<Args...>::_finalize_side_extension_handlers() noexcept {
    if (_side_extension_stages.empty()) {
        _side_ext_route_table.clear();
        return;
    }
    _side_ext_route_table.assign(
        std::max<size_t>(_extension_boundaries.size(), 1u),
        detail::kWavefrontInvalidQueue);
    for (size_t bi = 0u; bi < _extension_boundaries.size(); ++bi) {
        if (bi >= _md_plan.boundary_domains.size() || _md_plan.boundary_domains[bi] == 0u) {
            continue;
        }
        const auto &b = _extension_boundaries[bi];
        luisa::vector<size_t> active;
        for (size_t si = 0u; si < _side_extension_stages.size(); ++si) {
            auto &reg = _side_extension_stages[si];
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
        _side_ext_route_table[b.index] = _side_extension_stages[active.front()].queue_id;
        const uint32_t target_node_q = _md_plan.nodes[b.to_index].side_queue_id;
        LUISA_ASSERT(target_node_q != detail::kWavefrontInvalidQueue,
                     "Side-domain extension boundary {} target node {} is not runnable.",
                     b.index, b.to_index);
        for (size_t k = 0u; k < active.size(); ++k) {
            auto &reg = _side_extension_stages[active[k]];
            reg.execution = reg.handler->execution();
            reg.is_blocking_async =
                reg.execution == WavefrontCoroExtensionExecution::blocking_async;
            if (reg.is_blocking_async) {
                reg.async_domain_index = _intern_async_domain(
                    reg.stage, reg.handler.get(), "side_stage", active[k]);
            }
            reg.next_queue_id = (k + 1u < active.size()) ?
                                    _side_extension_stages[active[k + 1u]].queue_id :
                                    target_node_q;
        }
        size_t suffix = active.size();
        while (suffix > 0u &&
               _side_extension_stages[active[suffix - 1u]].execution ==
                   WavefrontCoroExtensionExecution::before_resume) {
            --suffix;
        }
        if (suffix < active.size()) {
            luisa::vector<size_t> chain(
                active.begin() + static_cast<std::ptrdiff_t>(suffix),
                active.end());
            _side_extension_stages[chain.front()].before_resume_chain = std::move(chain);
        }
    }
    luisa::vector<uint32_t> canonical(_md_plan.side_queues.size());
    for (size_t q = 0u; q < _md_plan.side_queues.size(); ++q) {
        canonical[q] = static_cast<uint32_t>(q);
    }
    using BatchEntry = detail::WavefrontCoroResumeBatchEntry;
    luisa::vector<luisa::vector<BatchEntry>> batches(_side_extension_stages.size());
    for (size_t i = 0u; i < _side_extension_stages.size(); ++i) {
        for (size_t idx : _side_extension_stages[i].before_resume_chain) {
            batches[i].emplace_back(BatchEntry{
                .stage = &_side_extension_stages[idx].stage,
                .handler = _side_extension_stages[idx].handler.get()});
        }
    }
    for (size_t i = 0u; i < _side_extension_stages.size(); ++i) {
        if (batches[i].empty()) { continue; }
        for (size_t j = 0u; j < i; ++j) {
            if (batches[j].empty() ||
                canonical[_side_extension_stages[j].queue_id] != _side_extension_stages[j].queue_id ||
                _side_extension_stages[i].domain_id != _side_extension_stages[j].domain_id) {
                continue;
            }
            if (detail::wavefront_coro_resume_batch_compatible(
                    luisa::span<const BatchEntry>{batches[j]},
                    luisa::span<const BatchEntry>{batches[i]})) {
                canonical[_side_extension_stages[i].queue_id] = _side_extension_stages[j].queue_id;
                break;
            }
        }
    }
    for (auto &rq : _side_ext_route_table) {
        if (rq != detail::kWavefrontInvalidQueue && rq < canonical.size()) {
            rq = canonical[rq];
        }
    }
    for (auto &reg : _side_extension_stages) {
        if (reg.next_queue_id != detail::kWavefrontInvalidQueue && reg.next_queue_id < canonical.size()) {
            reg.next_queue_id = canonical[reg.next_queue_id];
        }
    }
}

template<typename... Args>
bool WavefrontCoroScheduler<Args...>::_poll_side_async(
    Stream &stream,
    CommandList &cmds,
    SideDispatchRuntime &rt,
    const WavefrontCoroSchedulerSnapshot &snap,
    bool wait_one,
    bool report_stats) noexcept {
    if (rt.in_flight_async.empty()) { return false; }
    auto complete_batch = [&](size_t idx) noexcept {
        auto batch = std::move(rt.in_flight_async[idx]);
        rt.in_flight_async.erase(rt.in_flight_async.begin() + static_cast<std::ptrdiff_t>(idx));
        auto &reg = _side_extension_stages[batch.stage_idx];
        const auto &dom = _md_plan.domains[reg.domain_id];
        auto idx_view = batch.indices_buffer.view(0u, batch.frame_count);
        {
            auto pub_snap = snap;
            pub_snap.in_flight_async_batches = static_cast<uint>(
                (rt.d0_in_flight_async_count != nullptr ? *rt.d0_in_flight_async_count : 0u) +
                rt.in_flight_async.size());
            pub_snap.max_async_batch_slots = _global_async_max_slots;
            detail::WavefrontCoroSchedulerSnapshotScope scope{pub_snap};
            reg.handler->publish_async(WavefrontCoroAsyncPublishContext{
                .stream = stream,
                .command_list = cmds,
                .frame_buffer = _side_frame_buffers[reg.domain_id].view(),
                .frame_indices = idx_view,
                .frame_count = batch.frame_count,
                .frame_capacity = dom.capacity,
                .stage = reg.stage,
                .scheduler_snapshot = pub_snap,
                .async_ticket = batch.ticket});
        }
        const auto &next_q = _md_plan.side_queues[reg.next_queue_id];
        if (rt.filtered_zero_streak.size() < _side_extension_stages.size()) {
            rt.filtered_zero_streak.resize(_side_extension_stages.size(), 0u);
        }
        bool use_filtered = false;
        if (batch.frame_count != 0u &&
            reg.handler->supports_filtered_advance() && _advance_ready_flags) {
            if (rt.filtered_zero_streak[batch.stage_idx] >= 2u) {
                rt.filtered_zero_streak[batch.stage_idx] = 0u;
            } else {
                use_filtered = true;
            }
        }
        if (use_filtered) {
            reg.handler->encode_advance_filter(WavefrontCoroAdvanceFilterContext{
                .stream = stream,
                .command_list = cmds,
                .frame_buffer = _side_frame_buffers[reg.domain_id].view(),
                .frame_indices = idx_view,
                .ready_flags = _advance_ready_flags.view(0u, batch.frame_count),
                .frame_count = batch.frame_count,
                .frame_capacity = dom.capacity,
                .stage = reg.stage});
            const auto &retry_q = _md_plan.side_queues[reg.queue_id];
            cmds << _side_enqueue_filtered_shader(
                        idx_view, _advance_ready_flags.view(0u, batch.frame_count),
                        _side_ring_slots, _side_tails,
                        make_uint4(next_q.ring_base, next_q.ring_cap, next_q.tail_index, batch.frame_count),
                        make_uint4(retry_q.ring_base, retry_q.ring_cap, retry_q.tail_index, batch.frame_count))
                        .dispatch(batch.frame_count);
            rt.has_pending_filtered_stage = true;
            rt.pending_filtered_stage = batch.stage_idx;
            rt.pending_filtered_next_queue = reg.next_queue_id;
            rt.pending_filtered_prev_next_tail =
                reg.next_queue_id < rt.tails.size() ? rt.tails[reg.next_queue_id] : 0u;
        } else {
            cmds << _side_enqueue_contiguous_shader(
                        idx_view, _side_ring_slots, _side_tails,
                        make_uint4(next_q.ring_base, next_q.ring_cap, next_q.tail_index, batch.frame_count))
                        .dispatch(batch.frame_count);
        }
        if (report_stats && reg.stats_index < _last_dispatch_stats.extensions.size()) {
            auto &st = _last_dispatch_stats.extensions[reg.stats_index];
            st.dispatch_count++;
            st.executed_count += batch.frame_count;
            st.peak_queued_count = std::max(st.peak_queued_count, batch.frame_count);
        }
        _last_dispatch_stats.extension_count += batch.frame_count;
        const size_t adom = reg.async_domain_index;
        if (rt.domain_async_in_flight != nullptr && adom < rt.domain_async_in_flight->size() &&
            (*rt.domain_async_in_flight)[adom] > 0u) {
            --(*rt.domain_async_in_flight)[adom];
        }
        if (rt.domain_slot_busy != nullptr && adom < rt.domain_slot_busy->size() &&
            batch.ticket.slot_index < (*rt.domain_slot_busy)[adom].size()) {
            (*rt.domain_slot_busy)[adom][batch.ticket.slot_index] = 0u;
        }
        rt.retired_async_buffers.emplace_back(std::move(batch.indices_buffer));
        rt.tails_dirty = true;
    };

    auto notify_side_async_handlers = [&](bool waiting_for_progress) noexcept {
        if (rt.in_flight_async.empty()) { return; }
        auto prog_snap = snap;
        prog_snap.in_flight_async_batches = static_cast<uint>(
            (rt.d0_in_flight_async_count != nullptr ? *rt.d0_in_flight_async_count : 0u) +
            rt.in_flight_async.size());
        prog_snap.max_async_batch_slots = _global_async_max_slots;
        luisa::vector<WavefrontCoroSchedulerExtensionHandler *> notified;
        for (const auto &b : rt.in_flight_async) {
            if (b.stage_idx >= _side_extension_stages.size()) { continue; }
            auto *handler = _side_extension_stages[b.stage_idx].handler.get();
            if (handler == nullptr) { continue; }
            if (std::find(notified.begin(), notified.end(), handler) != notified.end()) {
                continue;
            }
            notified.push_back(handler);
            handler->on_async_scheduler_progress(prog_snap, waiting_for_progress);
        }
    };

    auto find_matching_batch = [&](size_t stage_idx,
                                   WavefrontCoroSchedulerExtensionHandler *handler,
                                   const WavefrontCoroAsyncBatchTicket &tk) noexcept -> size_t {
        if (!tk.valid()) {
            for (size_t k = 0u; k < rt.in_flight_async.size(); ++k) {
                if (rt.in_flight_async[k].stage_idx == stage_idx) { return k; }
            }
            return rt.in_flight_async.size();
        }
        for (size_t k = 0u; k < rt.in_flight_async.size(); ++k) {
            const auto &b = rt.in_flight_async[k];
            if (b.stage_idx < _side_extension_stages.size() &&
                _side_extension_stages[b.stage_idx].handler.get() == handler &&
                b.ticket.slot_index == tk.slot_index &&
                b.ticket.generation == tk.generation) {
                return k;
            }
        }
        return rt.in_flight_async.size();
    };

    notify_side_async_handlers(false);
    bool any_completed = false;
    auto poll_ready_once = [&]() noexcept -> bool {
        bool completed_here = false;
        luisa::vector<WavefrontCoroSchedulerExtensionHandler *> rejected_handlers;
        for (;;) {
            bool round_progressed = false;
            for (size_t i = 0u; i < rt.in_flight_async.size(); ++i) {
                const size_t st_idx = rt.in_flight_async[i].stage_idx;
                auto *handler = _side_extension_stages[st_idx].handler.get();
                if (handler == nullptr) { continue; }
                if (std::find(rejected_handlers.begin(), rejected_handlers.end(), handler) !=
                    rejected_handlers.end()) {
                    continue;
                }
                WavefrontCoroAsyncBatchTicket ready_ticket{};
                if (!handler->poll_async_ready(ready_ticket)) { continue; }
                const size_t match = find_matching_batch(st_idx, handler, ready_ticket);
                if (match < rt.in_flight_async.size()) {
                    complete_batch(match);
                    any_completed = true;
                    completed_here = true;
                    round_progressed = true;
                    break;
                }
                rejected_handlers.push_back(handler);
            }
            if (!round_progressed) { break; }
        }
        return completed_here;
    };
    static_cast<void>(poll_ready_once());
    if (!any_completed && wait_one && !rt.in_flight_async.empty()) {
        if (!cmds.empty()) { stream << cmds.commit(); }
        notify_side_async_handlers(true);
        if (poll_ready_once()) { return true; }
        for (uint attempt = 0u; attempt < 64u && !any_completed && !rt.in_flight_async.empty(); ++attempt) {
            bool any_wait_succeeded = false;
            luisa::vector<WavefrontCoroSchedulerExtensionHandler *> tried_handlers;
            luisa::vector<std::pair<size_t, WavefrontCoroSchedulerExtensionHandler *>> candidates;
            for (const auto &b : rt.in_flight_async) {
                if (b.stage_idx >= _side_extension_stages.size()) { continue; }
                auto *handler = _side_extension_stages[b.stage_idx].handler.get();
                if (handler == nullptr) { continue; }
                if (std::find(tried_handlers.begin(), tried_handlers.end(), handler) != tried_handlers.end()) {
                    continue;
                }
                tried_handlers.push_back(handler);
                candidates.emplace_back(b.stage_idx, handler);
            }
            for (auto [st_idx, handler] : candidates) {
                WavefrontCoroAsyncBatchTicket ready_ticket{};
                if (!handler->wait_async_any(ready_ticket)) { continue; }
                any_wait_succeeded = true;
                const size_t match = find_matching_batch(st_idx, handler, ready_ticket);
                if (match < rt.in_flight_async.size()) {
                    complete_batch(match);
                    any_completed = true;
                    break;
                }
            }
            if (!any_wait_succeeded) { break; }
        }
    }
    return any_completed;
}

template<typename... Args>
void WavefrontCoroScheduler<Args...>::_encode_side_node(
    CommandList &cmds, SideDispatchRuntime &rt, uint32_t qid, bool report_stats,
    uint64_t &resumed_count, compute::detail::prototype_to_shader_invocation_t<Args>... args) noexcept {
    const auto &q = _md_plan.side_queues[qid];
    const size_t ni = q.owner_index;
    const uint32_t head = rt.heads[qid];
    const uint32_t count = rt.tails[qid] - rt.heads[qid];
    LUISA_ASSERT(count != 0u && count <= q.capacity,
                 "Invalid side queue {} batch of {} in capacity {}.", qid, count, q.capacity);
    rt.heads[qid] += count;
    cmds << _side_resume_kernels[ni](
                _side_ext_scratch_indices, _side_ring_slots, _side_tails,
                make_uint4(q.ring_base, q.ring_cap, head, count),
                args...)
                .dispatch(count);
    resumed_count += count;
    if (report_stats && ni < _last_dispatch_stats.continuations.size()) {
        auto &st = _last_dispatch_stats.continuations[ni];
        st.dispatch_count++;
        st.executed_count += count;
        st.peak_queued_count = std::max(st.peak_queued_count, count);
    }
    rt.tails_dirty = true;
    if (_md_plan.domains[q.domain_id].parent_domain_id == 0u) {
        rt.dirty_d0_counts = true;
    }
}

template<typename... Args>
void WavefrontCoroScheduler<Args...>::_encode_group_entries(
    CommandList &cmds, SideDispatchRuntime &rt, const detail::WavefrontSpawnSitePlan &site,
    uint32_t batch, bool report_stats, uint64_t &resumed_count,
    compute::detail::prototype_to_shader_invocation_t<Args>... args) noexcept {
    // All entry rings receive a known prefix from the same admission.
    // Consume only this snapshot. Resume outputs, joins and extensions
    // remain behind the normal count readback.
    auto launch = [&](uint32_t qid) noexcept {
        rt.tails[qid] += batch;
        if (report_stats) { ++_last_dispatch_stats.grouped_entry_dispatches; }
        _encode_side_node(cmds, rt, qid, report_stats, resumed_count, args...);
    };
    if (site.parent_domain_id != 0u && site.has_stolen_job) {
        launch(_md_plan.nodes[*site.stolen_entry_node_index].side_queue_id);
    }
    for (auto cd : site.child_domains) {
        launch(_md_plan.domains[cd].admission_queue_id);
    }
    if (report_stats) {
        ++_last_dispatch_stats.grouped_admission_batches;
        _last_dispatch_stats.grouped_parent_count += batch;
    }
}

template<typename... Args>
bool WavefrontCoroScheduler<Args...>::_step_side_domain(
    Stream &stream,
    CommandList &cmds,
    SideDispatchRuntime &rt,
    uint3 dispatch_size,
    const WavefrontCoroSchedulerSnapshot &snap,
    bool allow_deferred,
    bool report_stats,
    uint64_t &resumed_count,
    compute::detail::prototype_to_shader_invocation_t<Args>... args) noexcept {
    const size_t Q = _md_plan.side_queues.size();
    auto q_count = [&](uint32_t qid) noexcept -> uint32_t {
        return rt.tails[qid] - rt.heads[qid];
    };
    auto flush_cmds = [&]() noexcept {
        if (!cmds.empty()) { stream << cmds.commit(); }
    };

    uint32_t best_q = detail::kWavefrontInvalidQueue;
    uint32_t best_depth = 0u;
    uint32_t best_count = 0u;
    for (size_t qid = 0u; qid < Q; ++qid) {
        const auto &q = _md_plan.side_queues[qid];
        if (q.kind == detail::WavefrontSideQueueInfo::Kind::free_pool) { continue; }
        const uint32_t c = q_count(static_cast<uint32_t>(qid));
        if (c == 0u) { continue; }
        if (q.kind == detail::WavefrontSideQueueInfo::Kind::spawner) {
            const auto &site = _md_plan.spawn_sites[q.owner_index];
            uint32_t avail = std::numeric_limits<uint32_t>::max();
            for (uint32_t cd : site.child_domains) {
                avail = std::min(avail, q_count(_md_plan.domains[cd].free_queue_id));
            }
            if (avail == 0u) { continue; }
        } else if (q.kind == detail::WavefrontSideQueueInfo::Kind::extension) {
            const auto &reg = _side_extension_stages[q.owner_index];
            const bool is_def = reg.handler != nullptr && reg.handler->defer_while_other_queues_nonempty();
            if (is_def != allow_deferred) { continue; }
            if (reg.is_blocking_async) {
                const size_t total_in_flight =
                    (rt.d0_in_flight_async_count != nullptr ? *rt.d0_in_flight_async_count : 0u) +
                    rt.in_flight_async.size();
                if (_global_async_max_slots == 0u || total_in_flight >= _global_async_max_slots) {
                    continue;
                }
                const size_t adom = reg.async_domain_index;
                uint max_slots = (adom < _domain_max_async_slots.size()) ?
                                     _domain_max_async_slots[adom] :
                                     _global_async_max_slots;
                max_slots = std::min(
                    max_slots,
                    std::max<uint>(1u, reg.handler->current_async_in_flight_limit()));
                const uint cur_in_flight =
                    (rt.domain_async_in_flight != nullptr &&
                     adom < rt.domain_async_in_flight->size()) ?
                        (*rt.domain_async_in_flight)[adom] :
                        0u;
                if (cur_in_flight >= max_slots) { continue; }
            }
        } else if (allow_deferred) {
            continue;
        }
        if (best_q == detail::kWavefrontInvalidQueue ||
            q.depth > best_depth ||
            (q.depth == best_depth && c > best_count)) {
            best_q = static_cast<uint32_t>(qid);
            best_depth = q.depth;
            best_count = c;
        }
    }
    if (best_q == detail::kWavefrontInvalidQueue) {
        return false;
    }

    const auto &q = _md_plan.side_queues[best_q];
    if (q.kind == detail::WavefrontSideQueueInfo::Kind::node) {
        _encode_side_node(cmds, rt, best_q, report_stats, resumed_count, args...);
        return true;
    }

    if (q.kind == detail::WavefrontSideQueueInfo::Kind::spawner) {
        const size_t se_i = q.owner_index;
        const auto &site = _md_plan.spawn_sites[se_i];
        uint32_t batch = q_count(best_q);
        luisa::vector<uint32_t> child_heads;
        child_heads.reserve(site.child_domains.size());
        for (uint32_t cd : site.child_domains) {
            const uint32_t cfq = _md_plan.domains[cd].free_queue_id;
            batch = std::min(batch, q_count(cfq));
            child_heads.emplace_back(rt.heads[cfq]);
        }
        const uint32_t sp_head = rt.heads[best_q];
        rt.heads[best_q] += batch;
        for (uint32_t cd : site.child_domains) {
            rt.heads[_md_plan.domains[cd].free_queue_id] += batch;
        }
        auto &staged_heads = rt.pending_uploads.emplace_back(std::move(child_heads));
        auto ch_view = _side_admit_child_heads.view(site.child_heads_offset, staged_heads.size());
        cmds << ch_view.copy_from(luisa::span{staged_heads})
             << _side_admit_shaders[se_i](
                    _side_ring_slots, _side_tails, _spawn_join_counters,
                    ch_view, sp_head, batch)
                    .dispatch(batch);
        if (rt.batch_group_entries && !rt.tails_dirty) {
            _encode_group_entries(cmds, rt, site, batch, report_stats, resumed_count, args...);
        }
        rt.tails_dirty = true;
        return true;
    }

    // Side-domain extension stage.
    const size_t si = q.owner_index;
    auto &reg = _side_extension_stages[si];
    const auto &dom = _md_plan.domains[reg.domain_id];
    const uint32_t head = rt.heads[best_q];
    const uint32_t count = q_count(best_q);
    rt.heads[best_q] += count;

    if (reg.is_blocking_async) {
        auto indices_buf = _device->create_buffer<uint>(count);
        cmds << _side_unwrap_ring_shader(
                    _side_ring_slots, indices_buf,
                    make_uint4(q.ring_base, q.ring_cap, head, count))
                    .dispatch(count);
        const size_t adom = reg.async_domain_index;
        uint max_slots = (adom < _domain_max_async_slots.size()) ?
                             _domain_max_async_slots[adom] :
                             std::max<uint>(1u, _global_async_max_slots);
        max_slots = std::min(
            max_slots,
            std::max<uint>(1u, reg.handler->current_async_in_flight_limit()));
        uint picked_slot = max_slots;
        if (rt.domain_slot_busy != nullptr && adom < rt.domain_slot_busy->size()) {
            auto &busy = (*rt.domain_slot_busy)[adom];
            const uint limit = std::min<uint>(max_slots, static_cast<uint>(busy.size()));
            for (uint s = 0u; s < limit; ++s) {
                if (busy[s] == 0u) {
                    picked_slot = s;
                    break;
                }
            }
        }
        LUISA_ASSERT(picked_slot < max_slots,
                     "Side-domain async slot table exhausted for stage {} (async_domain={}).",
                     si, adom);
        const WavefrontCoroAsyncBatchTicket ticket{
            .slot_index = picked_slot,
            .generation = ++_next_async_generation};
        CommandList *h_cmds = reg.handler->supports_command_list() ? &cmds : nullptr;
        if (h_cmds == nullptr) { flush_cmds(); }
        bool accepted = false;
        {
            auto submit_snap = snap;
            submit_snap.in_flight_async_batches = static_cast<uint>(
                (rt.d0_in_flight_async_count != nullptr ? *rt.d0_in_flight_async_count : 0u) +
                rt.in_flight_async.size());
            submit_snap.max_async_batch_slots = _global_async_max_slots;
            detail::WavefrontCoroSchedulerSnapshotScope scope{submit_snap};
            accepted = reg.handler->submit_async(WavefrontCoroExtensionDispatchContext{
                .stream = stream,
                .frame_buffer = _side_frame_buffers[reg.domain_id].view(),
                .frame_indices = indices_buf.view(0u, count),
                .frame_count = count,
                .frame_capacity = dom.capacity,
                .logical_dispatch_size = dispatch_size,
                .stage = reg.stage,
                .command_list = h_cmds,
                .source_queue_token = reg.queue_id,
                .scan_count = dom.capacity,
                .ungathered_scan = false,
                .scheduler_snapshot = submit_snap,
                .async_ticket = ticket});
        }
        if (accepted) {
            if (rt.domain_async_in_flight != nullptr && adom < rt.domain_async_in_flight->size()) {
                ++(*rt.domain_async_in_flight)[adom];
            }
            if (rt.domain_slot_busy != nullptr && adom < rt.domain_slot_busy->size() &&
                picked_slot < (*rt.domain_slot_busy)[adom].size()) {
                (*rt.domain_slot_busy)[adom][picked_slot] = 1u;
            }
            using AsyncBatch = typename SideDispatchRuntime::AsyncBatch;
            rt.in_flight_async.emplace_back(AsyncBatch{
                .stage_idx = si,
                .frame_count = count,
                .ticket = ticket,
                .indices_buffer = std::move(indices_buf)});
            return true;
        }
        // Handler declined async submission; fall through to synchronous dispatch_queue below.
        rt.retired_async_buffers.emplace_back(std::move(indices_buf));
    }

    BufferView<uint> indices;
    if (reg.is_blocking_async) {
        indices = rt.retired_async_buffers.back().view(0u, count);
    } else {
        cmds << _side_unwrap_ring_shader(
                    _side_ring_slots, _side_ext_scratch_indices,
                    make_uint4(q.ring_base, q.ring_cap, head, count))
                    .dispatch(count);
        indices = _side_ext_scratch_indices.view(0u, count);
    }
    if (!reg.before_resume_chain.empty()) {
        for (size_t chain_si : reg.before_resume_chain) {
            auto &st = _side_extension_stages[chain_si];
            CommandList *h_cmds = st.handler->supports_command_list() ? &cmds : nullptr;
            if (h_cmds == nullptr) { flush_cmds(); }
            {
                detail::WavefrontCoroSchedulerSnapshotScope scope{snap};
                indices = st.handler->dispatch_queue(WavefrontCoroExtensionDispatchContext{
                    .stream = stream,
                    .frame_buffer = _side_frame_buffers[reg.domain_id].view(),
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
            if (report_stats && st.stats_index < _last_dispatch_stats.extensions.size()) {
                auto &est = _last_dispatch_stats.extensions[st.stats_index];
                est.dispatch_count++;
                est.executed_count += count;
                est.peak_queued_count = std::max(est.peak_queued_count, count);
            }
            _last_dispatch_stats.extension_count += count;
        }
        const size_t target_ni = reg.stage.boundary->to_index;
        cmds << _side_resume_kernels[target_ni](
                    indices, _side_ring_slots, _side_tails,
                    make_uint4(0u, 0u, 0u, count),
                    args...)
                    .dispatch(count);
        resumed_count += count;
        if (report_stats && target_ni < _last_dispatch_stats.continuations.size()) {
            auto &cst = _last_dispatch_stats.continuations[target_ni];
            cst.dispatch_count++;
            cst.executed_count += count;
            cst.peak_queued_count = std::max(cst.peak_queued_count, count);
        }
        if (dom.parent_domain_id == 0u) {
            rt.dirty_d0_counts = true;
        }
    } else {
        CommandList *h_cmds = reg.handler->supports_command_list() ? &cmds : nullptr;
        if (h_cmds == nullptr) { flush_cmds(); }
        {
            detail::WavefrontCoroSchedulerSnapshotScope scope{snap};
            indices = reg.handler->dispatch_queue(WavefrontCoroExtensionDispatchContext{
                .stream = stream,
                .frame_buffer = _side_frame_buffers[reg.domain_id].view(),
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
        const auto &next_q = _md_plan.side_queues[reg.next_queue_id];
        if (rt.filtered_zero_streak.size() < _side_extension_stages.size()) {
            rt.filtered_zero_streak.resize(_side_extension_stages.size(), 0u);
        }
        bool use_sync_filtered = false;
        if (count != 0u &&
            reg.handler->supports_filtered_advance() && _advance_ready_flags) {
            if (rt.filtered_zero_streak[si] >= 2u) {
                rt.filtered_zero_streak[si] = 0u;
            } else {
                use_sync_filtered = true;
            }
        }
        if (use_sync_filtered) {
            reg.handler->encode_advance_filter(WavefrontCoroAdvanceFilterContext{
                .stream = stream,
                .command_list = cmds,
                .frame_buffer = _side_frame_buffers[reg.domain_id].view(),
                .frame_indices = indices,
                .ready_flags = _advance_ready_flags.view(0u, count),
                .frame_count = count,
                .frame_capacity = dom.capacity,
                .stage = reg.stage});
            cmds << _side_enqueue_filtered_shader(
                        indices, _advance_ready_flags.view(0u, count),
                        _side_ring_slots, _side_tails,
                        make_uint4(next_q.ring_base, next_q.ring_cap, next_q.tail_index, count),
                        make_uint4(q.ring_base, q.ring_cap, q.tail_index, count))
                        .dispatch(count);
            rt.has_pending_filtered_stage = true;
            rt.pending_filtered_stage = si;
            rt.pending_filtered_next_queue = reg.next_queue_id;
            rt.pending_filtered_prev_next_tail =
                reg.next_queue_id < rt.tails.size() ? rt.tails[reg.next_queue_id] : 0u;
        } else {
            cmds << _side_enqueue_contiguous_shader(
                        indices, _side_ring_slots, _side_tails,
                        make_uint4(next_q.ring_base, next_q.ring_cap, next_q.tail_index, count))
                        .dispatch(count);
        }
        if (report_stats && reg.stats_index < _last_dispatch_stats.extensions.size()) {
            auto &est = _last_dispatch_stats.extensions[reg.stats_index];
            est.dispatch_count++;
            est.executed_count += count;
            est.peak_queued_count = std::max(est.peak_queued_count, count);
        }
        _last_dispatch_stats.extension_count += count;
    }
    rt.tails_dirty = true;
    return true;
}

}// namespace luisa::compute::coro
