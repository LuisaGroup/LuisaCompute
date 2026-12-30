//
// Non-template planning, layout construction, and explicit instantiations for
// FusedCoroScheduler.
//

#include <luisa/core/logging.h>
#include <luisa/coro/schedulers/fused.h>
#include <luisa/runtime/buffer.h>

#include <luisa/coro/schedulers/detail/queue_layout.h>

#include <algorithm>

namespace luisa::compute::coro::detail {

namespace {

void fused_append_unique(luisa::vector<size_t> &vec, size_t val) noexcept {
    if (std::find(vec.begin(), vec.end(), val) == vec.end()) {
        vec.emplace_back(val);
    }
}

void fused_sort_unique(luisa::vector<size_t> &vec) noexcept {
    std::sort(vec.begin(), vec.end());
    vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
}

const FusedQueueInfo &fused_add_queue(
    FusedCoroPlan &plan,
    FusedQueueInfo::Kind kind,
    uint32_t domain_id,
    size_t owner_index) noexcept {
    const uint32_t cap = plan.domains[domain_id].capacity;
    // The takeover task can be the last arrival. It then enqueues
    // its own parent in the same resume dispatch. Domain 0 also
    // manages free slots from device code.
    const bool self_enqueue = kind == FusedQueueInfo::Kind::resume ||
                              (kind == FusedQueueInfo::Kind::free_pool && domain_id == 0u);
    const auto ring_cap = coro_ring_slots(cap, self_enqueue);
    const uint32_t qid = static_cast<uint32_t>(plan.queues.size());
    FusedQueueInfo qi;
    qi.kind = kind;
    qi.domain_id = domain_id;
    qi.depth = plan.domains[domain_id].depth;
    qi.capacity = cap;
    qi.ring_base = coro_reserve_slots(plan.ring_size, ring_cap);
    qi.ring_cap = ring_cap;
    qi.tail_index = qid;
    qi.owner_index = owner_index;
    plan.queues.emplace_back(qi);
    return plan.queues.back();
}

}// namespace

FusedCoroPlan build_fused_coro_plan(
    const CoroGraph &graph,
    const CoroFrameDesc &root_frame,
    const FusedCoroSchedulerConfig &config,
    bool disable_packed_soa) noexcept {
    FusedCoroPlan plan;
    plan.has_spawn = graph.spawn_edge_count() != 0u;
    for (const auto &b : graph.boundaries()) {
        if (!b.extensions.empty()) {
            plan.has_extensions = true;
            break;
        }
    }

    plan.nodes.assign(graph.nodes().begin(), graph.nodes().end());
    plan.frame_domains.assign(graph.frame_domains().begin(), graph.frame_domains().end());
    plan.spawn_edges.assign(graph.spawn_edges().begin(), graph.spawn_edges().end());
    plan.join_edges.assign(graph.join_edges().begin(), graph.join_edges().end());

    const size_t total_nodes = graph.node_count();
    const size_t G = std::max<size_t>(graph.frame_domain_count(), 1u);
    const uint32_t root_cap = std::max<uint32_t>(config.thread_count, 1u);
    const uint32_t child_cap = config.child_frame_capacity != 0u ?
                                   config.child_frame_capacity :
                                   root_cap;

    plan.domains.resize(G);
    plan.domains[0].capacity = root_cap;
    plan.domains[0].depth = 0u;
    plan.domains[0].parent_domain_id = 0u;
    plan.domains[0].entry_node_index =
        graph.frame_domain_count() > 0u ? graph.frame_domain(0u).entry_node_index : 0u;
    plan.domains[0].frame_desc =
        graph.frame_domain_count() > 0u ? graph.frame_domain(0u).frame_desc : root_frame;
    plan.domains[0].io_plan = coro_frame_make_io_plan(
        graph, plan.domains[0].frame_desc.frame_field_count(),
        {.externalize_target_token = true}, 0u);
    plan.max_domain_capacity = root_cap;

    for (size_t d = 1u; d < G; ++d) {
        const auto &fd = graph.frame_domain(d);
        auto &dom = plan.domains[d];
        dom.capacity = child_cap;
        dom.depth = static_cast<uint32_t>(fd.depth);
        dom.entry_node_index = fd.entry_node_index;
        dom.parent_slot_field = fd.parent_slot_field;
        dom.frame_desc = fd.frame_desc;
        dom.io_plan = coro_frame_make_io_plan(
            graph, dom.frame_desc.frame_field_count(),
            {.externalize_target_token = true}, d);
        plan.max_depth = std::max(plan.max_depth, dom.depth);
        plan.max_domain_capacity = std::max(plan.max_domain_capacity, dom.capacity);
    }

    for (size_t se_i = 0u; se_i < graph.spawn_edge_count(); ++se_i) {
        const auto &se = graph.spawn_edge(se_i);
        for (size_t j = 0u; j < se.jobs.size(); ++j) {
            const size_t cd = se.jobs[j].child_domain_id;
            LUISA_ASSERT(cd > 0u && cd < G, "Invalid child domain_id {} in SpawnEdge {}.", cd, se_i);
            plan.domains[cd].parent_domain_id = se.parent_domain_id;
            plan.domains[cd].owner_spawn_edge_idx = se_i;
            plan.domains[cd].owner_job_idx = j;
        }
    }
    for (size_t je_i = 0u; je_i < graph.join_edge_count(); ++je_i) {
        const auto &je = graph.join_edge(je_i);
        if (je.child_domain_id > 0u && je.child_domain_id < G) {
            plan.domains[je.child_domain_id].owner_join_edge_idx = je_i;
        }
    }
    for (size_t d = 0u; d < G; ++d) {
        size_t cur = d;
        while (true) {
            plan.domains[d].ancestor_chain.emplace_back(cur);
            if (cur == 0u) { break; }
            cur = plan.domains[cur].parent_domain_id;
        }
    }

    // Track per-domain extension boundary fields.
    plan.boundary_domains.resize(graph.boundary_count(), 0u);
    luisa::vector<luisa::vector<size_t>> boundary_fields_per_domain(G);
    luisa::vector<luisa::vector<size_t>> boundary_standalone_per_domain(G);
    for (size_t bi = 0u; bi < graph.boundary_count(); ++bi) {
        const auto &b = graph.boundary(bi);
        const size_t d = graph.node(b.from_index).domain_id;
        plan.boundary_domains[bi] = d;
        if (b.extensions.empty()) { continue; }
        auto &bf = boundary_fields_per_domain[d];
        auto &bs = boundary_standalone_per_domain[d];
        for (const auto &st : b.stages) {
            for (size_t f : st.reconstruct_slots) { fused_append_unique(bf, f); }
            for (size_t f : st.def.slots) { fused_append_unique(bf, f); }
            for (size_t f : st.required_def.slots) { fused_append_unique(bf, f); }
        }
        for (const auto &bind : b.bindings) {
            auto slots = bind.reconstruct_slots();
            for (size_t f : slots) { fused_append_unique(bf, f); }
            if (slots.size() == 1u) {
                fused_append_unique(bs, slots.front());
            }
        }
    }

    // Reserved fields needed per domain, propagated bottom-up.
    for (size_t d = 0u; d < G; ++d) {
        auto &nr = plan.domains[d].needed_reserved;
        nr.fill(false);
        nr[6u] = true;
        for (size_t ni = 0u; ni < total_nodes; ++ni) {
            if (graph.node(ni).domain_id != d) { continue; }
            for (size_t f : plan.domains[d].io_plan.input_fields[ni]) {
                if (f < CoroFrameDesc::reserved_field_count - 1u) { nr[f] = true; }
            }
            for (size_t f : plan.domains[d].io_plan.relocation_fields[ni]) {
                if (f < CoroFrameDesc::reserved_field_count - 1u) { nr[f] = true; }
            }
        }
    }
    for (size_t d = G; d-- > 1u;) {
        for (size_t r = 0u; r < CoroFrameDesc::reserved_field_count - 1u; ++r) {
            if (plan.domains[d].needed_reserved[r]) {
                plan.domains[plan.domains[d].parent_domain_id].needed_reserved[r] = true;
            }
        }
    }

    // Collect per-domain preserved parent fields (shared_read + seed + writeback)
    // so register-fused transitions and extension cuts never drop live cross-domain data.
    for (size_t se_i = 0u; se_i < graph.spawn_edge_count(); ++se_i) {
        const auto &se = graph.spawn_edge(se_i);
        auto &pf = plan.domains[se.parent_domain_id].preserved_fields;
        for (const auto &jg : se.jobs) {
            for (const auto &m : jg.shared_read_mappings) {
                fused_append_unique(pf, m.parent_field_index);
            }
            for (const auto &m : jg.seed_mappings) {
                fused_append_unique(pf, m.parent_field_index);
            }
        }
    }
    for (size_t je_i = 0u; je_i < graph.join_edge_count(); ++je_i) {
        const auto &je = graph.join_edge(je_i);
        auto &pf = plan.domains[je.parent_domain_id].preserved_fields;
        for (const auto &wb : je.writeback_mappings) {
            fused_append_unique(pf, wb.parent_field_index);
        }
    }
    for (size_t d = 0u; d < G; ++d) {
        fused_sort_unique(plan.domains[d].preserved_fields);
    }

    // Build storage layouts for ALL domains (with omitted shared_read on joined children).
    for (size_t d = 0u; d < G; ++d) {
        auto &dom = plan.domains[d];
        const auto &desc = dom.frame_desc;
        const size_t fc = desc.frame_field_count();
        dom.omitted_field_flags.assign(fc, 0u);
        luisa::vector<size_t> omitted_fields;

        const auto *owner_jg =
            (d > 0u && dom.owner_spawn_edge_idx < graph.spawn_edge_count() &&
             dom.owner_job_idx < graph.spawn_edge(dom.owner_spawn_edge_idx).jobs.size()) ?
                &graph.spawn_edge(dom.owner_spawn_edge_idx).jobs[dom.owner_job_idx] :
                nullptr;
        const auto *owner_je =
            (d > 0u && dom.owner_join_edge_idx < graph.join_edge_count()) ?
                &graph.join_edge(dom.owner_join_edge_idx) :
                nullptr;

        if (owner_jg != nullptr) {
            for (const auto &m : owner_jg->shared_read_mappings) {
                if (m.child_field_index < CoroFrameDesc::reserved_field_count) { continue; }
                if (dom.parent_slot_field && m.child_field_index == *dom.parent_slot_field) {
                    continue;
                }
                bool keep_local = false;
                for (const auto &sm : owner_jg->seed_mappings) {
                    if (sm.child_field_index == m.child_field_index) { keep_local = true; break; }
                }
                if (!keep_local && owner_je != nullptr) {
                    for (const auto &wb : owner_je->writeback_mappings) {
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
                    fused_append_unique(omitted_fields, m.child_field_index);
                    if (m.child_field_index < fc) {
                        dom.omitted_field_flags[m.child_field_index] = 1u;
                    }
                }
            }
        }
        fused_sort_unique(omitted_fields);

        luisa::vector<size_t> standalone;
        for (size_t r = 0u; r < CoroFrameDesc::reserved_field_count; ++r) {
            if (dom.needed_reserved[r]) { fused_append_unique(standalone, r); }
        }
        if (dom.parent_slot_field) { fused_append_unique(standalone, *dom.parent_slot_field); }
        for (size_t f : dom.preserved_fields) { fused_append_unique(standalone, f); }
        if (owner_jg != nullptr) {
            for (const auto &m : owner_jg->seed_mappings) {
                fused_append_unique(standalone, m.child_field_index);
            }
            for (const auto &m : owner_jg->shared_read_mappings) {
                if (m.child_field_index < fc && dom.omitted_field_flags[m.child_field_index] == 0u) {
                    fused_append_unique(standalone, m.child_field_index);
                }
            }
        }
        if (owner_je != nullptr) {
            for (const auto &wb : owner_je->writeback_mappings) {
                fused_append_unique(standalone, wb.child_field_index);
            }
        }
        for (size_t f : boundary_standalone_per_domain[d]) {
            fused_append_unique(standalone, f);
        }
        fused_sort_unique(standalone);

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
        for (size_t ni = 0u; ni < total_nodes; ++ni) {
            if (graph.node(ni).domain_id != d) { continue; }
            push_non_empty(dom.io_plan.input_fields[ni]);
            push_non_empty(dom.io_plan.relocation_fields[ni]);
            for (const auto &out_vec : dom.io_plan.transition_output_fields[ni]) {
                push_non_empty(out_vec);
            }
        }
        push_non_empty(boundary_fields_per_domain[d]);
        push_non_empty(standalone);

        if (config.global_memory_soa && !disable_packed_soa) {
            dom.layout = CoroFrameStorageLayout::make_packed_runtime_soa(
                desc, dom.capacity, active_sets, standalone, false,
                config.frame_pack_min_jaccard_pct, omitted_fields);
        } else if (config.global_memory_soa) {
            dom.layout = CoroFrameStorageLayout::make_runtime_soa(
                desc, dom.capacity, omitted_fields);
        } else {
            dom.layout = CoroFrameStorageLayout::make_aos(desc, dom.capacity);
        }
    }

    // Allocate ring queues for every domain (free pool + fused resume queue),
    // every SpawnEdge (spawner queue), and every extension stage.
    for (size_t d = 0u; d < G; ++d) {
        const auto &fq = fused_add_queue(
            plan, FusedQueueInfo::Kind::free_pool, static_cast<uint32_t>(d), d);
        plan.domains[d].free_queue_id = fq.tail_index;
        const auto &rq = fused_add_queue(
            plan, FusedQueueInfo::Kind::resume, static_cast<uint32_t>(d), d);
        plan.domains[d].resume_queue_id = rq.tail_index;
    }

    plan.spawn_sites.resize(graph.spawn_edge_count());
    uint32_t jc_offset = 0u;
    uint32_t ch_offset = 0u;
    for (size_t se_i = 0u; se_i < graph.spawn_edge_count(); ++se_i) {
        const auto &se = graph.spawn_edge(se_i);
        auto &site = plan.spawn_sites[se_i];
        site.site_index = se.site_index;
        site.spawn_edge_index = se_i;
        site.parent_domain_id = static_cast<uint32_t>(se.parent_domain_id);
        site.depth = static_cast<uint32_t>(se.depth);
        site.from_node_index = se.from_node_index;
        site.after_spawn_node_index = se.after_spawn_node_index;
        site.stolen_entry_node_index = se.stolen_entry_node_index;
        site.spawn_token = static_cast<uint32_t>(se.spawn_token);
        site.join_token = se.join_token ? static_cast<uint32_t>(*se.join_token) : 0u;
        site.has_stolen_job = se.has_stolen_job;
        site.join_counter_offset = coro_reserve_slots(
            jc_offset, plan.domains[site.parent_domain_id].capacity);
        site.child_heads_offset = coro_reserve_slots(ch_offset, se.jobs.size());
        site.child_domains.reserve(se.jobs.size());
        for (const auto &jg : se.jobs) {
            site.child_domains.emplace_back(static_cast<uint32_t>(jg.child_domain_id));
        }
        site.initial_join_count = static_cast<uint32_t>(se.jobs.size()) +
                                  static_cast<uint32_t>(site.has_stolen_job);
        for (size_t je_i = 0u; je_i < graph.join_edge_count(); ++je_i) {
            const auto &je = graph.join_edge(je_i);
            if (je.parent_domain_id != se.parent_domain_id ||
                je.site_index != se.site_index ||
                je.after_spawn_node_index != se.after_spawn_node_index) {
                continue;
            }
            site.join_edge_indices.emplace_back(je_i);
            for (const auto &wb : je.writeback_mappings) {
                fused_append_unique(site.sibling_wb_parent_fields, wb.parent_field_index);
            }
        }
        const auto &sq = fused_add_queue(
            plan, FusedQueueInfo::Kind::spawner, site.parent_domain_id, se_i);
        site.spawner_queue_id = sq.tail_index;
    }
    plan.total_join_counter_slots = jc_offset;
    plan.total_spawn_jobs = ch_offset;

    for (size_t bi = 0u; bi < graph.boundary_count(); ++bi) {
        const auto &b = graph.boundary(bi);
        if (b.extensions.empty()) { continue; }
        const size_t d = plan.boundary_domains[bi];
        for (size_t si = 0u; si < b.stages.size(); ++si) {
            const size_t stage_idx = plan.ext_stages.size();
            const auto &eq = fused_add_queue(
                plan, FusedQueueInfo::Kind::extension, static_cast<uint32_t>(d), stage_idx);
            plan.ext_stages.emplace_back(FusedExtStagePlan{
                .boundary_index = bi,
                .stage_index_in_boundary = si,
                .domain_id = static_cast<uint32_t>(d),
                .depth = plan.domains[d].depth,
                .queue_id = eq.tail_index});
        }
    }

    // Reserve one extra tail slot for domain-0's on-demand GPU free-slot pop head.
    LUISA_ASSERT(plan.queues.size() < std::numeric_limits<uint32_t>::max(),
                 "Fused queue tail count exceeds the device index range.");
    plan.d0_free_head_tail_index = static_cast<uint32_t>(plan.queues.size());
    plan.total_tail_slots = plan.d0_free_head_tail_index + 1u;

    return plan;
}

bool fused_plan_is_field_omitted(
    const FusedCoroPlan &plan,
    size_t dom_id,
    size_t field_index,
    bool soa) noexcept {
    if (!soa || dom_id >= plan.domains.size()) { return false; }
    const auto &flags = plan.domains[dom_id].omitted_field_flags;
    return field_index < flags.size() && flags[field_index] != 0u;
}

FusedResolvedField fused_plan_resolve_field(
    const FusedCoroPlan &plan,
    size_t dom_id,
    size_t field_index,
    bool soa) noexcept {
    FusedResolvedField res{.domain_id = dom_id, .field_index = field_index};
    while (res.domain_id > 0u &&
           fused_plan_is_field_omitted(plan, res.domain_id, res.field_index, soa)) {
        const auto &dom = plan.domains[res.domain_id];
        const auto &jg = plan.spawn_edges[dom.owner_spawn_edge_idx].jobs[dom.owner_job_idx];
        bool found = false;
        for (const auto &m : jg.shared_read_mappings) {
            if (m.child_field_index == res.field_index) {
                res.hop_domains.emplace_back(res.domain_id);
                res.domain_id = dom.parent_domain_id;
                res.field_index = m.parent_field_index;
                found = true;
                break;
            }
        }
        LUISA_ASSERT(found, "Failed to resolve omitted shared_read field {} in domain {}.",
                     res.field_index, res.domain_id);
    }
    return res;
}

luisa::vector<size_t> fused_plan_filter_store_fields(
    const FusedCoroPlan &plan,
    size_t dom_id,
    bool soa,
    luisa::span<const size_t> fields,
    luisa::span<const size_t> exclude) noexcept {
    const auto &dom = plan.domains[dom_id];
    luisa::vector<size_t> out;
    out.reserve(fields.size());
    for (size_t f : fields) {
        if (fused_plan_is_field_omitted(plan, dom_id, f, soa)) { continue; }
        if (dom_id > 0u && dom.parent_slot_field && f == *dom.parent_slot_field) { continue; }
        if (std::find(exclude.begin(), exclude.end(), f) != exclude.end()) { continue; }
        fused_append_unique(out, f);
    }
    fused_sort_unique(out);
    return out;
}

FusedActiveDomains fused_plan_active_domains(
    const FusedCoroPlan &plan,
    luisa::span<const uint8_t> domain_has_cut) noexcept {
    const size_t G = plan.domains.size();
    FusedActiveDomains out;
    out.domain_active.assign(G, 0u);
    out.site_needs_cut.assign(plan.spawn_sites.size(), 0u);
    bool any_cut = false;
    luisa::vector<uint8_t> subtree_has_cut(G, 0u);
    for (size_t d = 0u; d < G && d < domain_has_cut.size(); ++d) {
        if (domain_has_cut[d] != 0u) {
            subtree_has_cut[d] = 1u;
            any_cut = true;
        }
    }
    if (!any_cut) { return out; }
    for (size_t d = G; d-- > 1u;) {
        if (subtree_has_cut[d] != 0u) {
            subtree_has_cut[plan.domains[d].parent_domain_id] = 1u;
        }
    }
    out.domain_active[0] = 1u;
    for (size_t se_i = 0u; se_i < plan.spawn_sites.size(); ++se_i) {
        bool any_child_cut = false;
        for (uint32_t cd : plan.spawn_sites[se_i].child_domains) {
            if (cd < G && subtree_has_cut[cd] != 0u) {
                any_child_cut = true;
                break;
            }
        }
        if (any_child_cut) {
            out.site_needs_cut[se_i] = 1u;
            for (uint32_t cd : plan.spawn_sites[se_i].child_domains) {
                if (cd < G) { out.domain_active[cd] = 1u; }
            }
        }
    }
    for (size_t d = 1u; d < G; ++d) {
        if (subtree_has_cut[d] != 0u) { out.domain_active[d] = 1u; }
    }
    return out;
}

FusedCoroBufferSpec build_fused_coro_buffer_spec(
    const FusedCoroPlan &plan,
    luisa::span<const uint8_t> domain_active,
    bool uses_cut_runtime,
    bool any_filtered_advance,
    luisa::span<const CoroAsyncTransientStageInfo> async_stages,
    luisa::span<const uint> async_domain_caps,
    uint global_async_max_slots) noexcept {
    FusedCoroBufferSpec spec;
    spec.uses_cut_runtime = uses_cut_runtime;
    if (!uses_cut_runtime) { return spec; }
    const size_t G = plan.domains.size();
    spec.frame_buffer_bytes.assign(G, 0u);
    for (size_t d = 0u; d < G; ++d) {
        if (d < domain_active.size() && domain_active[d] != 0u) {
            const size_t bytes = std::max<size_t>(plan.domains[d].layout.size_bytes, 16u);
            spec.frame_buffer_bytes[d] = bytes;
            spec.usage.frame_bytes = coro_saturating_add(
                spec.usage.frame_bytes, static_cast<uint64_t>(bytes));
        }
    }
    spec.ring_slots_count = std::max<size_t>(plan.ring_size, 1u);
    spec.tails_count = std::max<size_t>(plan.total_tail_slots, 1u);
    spec.join_counters_count = std::max<size_t>(plan.total_join_counter_slots, 1u);
    spec.ext_scratch_indices_count = std::max<size_t>(plan.max_domain_capacity, 1u);
    spec.admit_child_heads_count = std::max<size_t>(plan.total_spawn_jobs, 1u);
    spec.advance_ready_flags_count =
        any_filtered_advance ? std::max<size_t>(plan.max_domain_capacity, 1u) : 0u;

    const auto add_u32 = [&](size_t count) noexcept {
        spec.usage.other_resident_bytes = coro_saturating_add(
            spec.usage.other_resident_bytes,
            static_cast<uint64_t>(count) * sizeof(uint));
    };
    add_u32(spec.ring_slots_count);
    add_u32(spec.tails_count);
    add_u32(spec.join_counters_count);
    add_u32(spec.ext_scratch_indices_count);
    add_u32(spec.admit_child_heads_count);
    add_u32(spec.advance_ready_flags_count);

    if (global_async_max_slots > 0u && !async_stages.empty()) {
        spec.usage.dispatch_transient_peak_bytes =
            coro_compute_async_transient_peak_bytes(
                async_stages, async_domain_caps, global_async_max_slots);
    }
    return spec;
}

luisa::vector<size_t> fused_plan_live_fields_for_node(
    const FusedCoroPlan &plan,
    size_t dom_id,
    size_t node_index,
    bool soa,
    luisa::span<const size_t> extra_fields,
    luisa::span<const size_t> exclude) noexcept {
    const auto &dom = plan.domains[dom_id];
    const size_t fc = dom.frame_desc.frame_field_count();
    luisa::vector<size_t> raw;
    if (node_index < dom.io_plan.relocation_fields.size()) {
        for (size_t f : dom.io_plan.relocation_fields[node_index]) {
            if (f < fc) { fused_append_unique(raw, f); }
        }
    }
    if (node_index < dom.io_plan.input_fields.size()) {
        for (size_t f : dom.io_plan.input_fields[node_index]) {
            if (f < fc) { fused_append_unique(raw, f); }
        }
    }
    for (size_t r = 0u; r < CoroFrameDesc::reserved_field_count - 1u; ++r) {
        if (dom.needed_reserved[r] && r < fc) {
            fused_append_unique(raw, r);
        }
    }
    for (size_t f : dom.preserved_fields) {
        if (f < fc) { fused_append_unique(raw, f); }
    }
    for (size_t f : extra_fields) {
        if (f < fc) { fused_append_unique(raw, f); }
    }
    return fused_plan_filter_store_fields(plan, dom_id, soa, raw, exclude);
}

}// namespace luisa::compute::coro::detail

namespace luisa::compute::coro {

// Explicit instantiations for common argument combinations.
template class FusedCoroScheduler<Buffer<int>>;
template class FusedCoroScheduler<Buffer<uint>>;
template class FusedCoroScheduler<int>;
template class FusedCoroScheduler<>;

}// namespace luisa::compute::coro
