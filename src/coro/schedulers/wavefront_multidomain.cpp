#include <luisa/coro/schedulers/detail/wavefront_multidomain.h>
#include <luisa/coro/schedulers/wavefront.h>

#include <algorithm>
#include <luisa/core/logging.h>
#include <luisa/core/stl/algorithm.h>

namespace luisa::compute::coro::detail {

namespace {

void md_append_unique(luisa::vector<size_t> &vec, size_t v) noexcept {
    if (std::find(vec.begin(), vec.end(), v) == vec.end()) {
        vec.emplace_back(v);
    }
}

void md_sort_unique(luisa::vector<size_t> &vec) noexcept {
    luisa::sort(vec.begin(), vec.end());
    vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
}

WavefrontSideQueueInfo &md_add_side_queue(
    WavefrontMultiDomainPlan &plan,
    WavefrontSideQueueInfo::Kind kind,
    uint32_t dom_id,
    size_t owner_index) noexcept {
    const auto &dom = plan.domains[dom_id];
    const uint32_t cap = dom.capacity;
    const uint32_t rcap = 2u * cap;
    const uint32_t qid = static_cast<uint32_t>(plan.side_queues.size());
    auto &q = plan.side_queues.emplace_back(WavefrontSideQueueInfo{
        .kind = kind,
        .domain_id = dom_id,
        .depth = dom.depth,
        .capacity = cap,
        .ring_base = plan.side_ring_size,
        .ring_cap = rcap,
        .tail_index = qid,
        .owner_index = owner_index});
    LUISA_ASSERT(plan.side_ring_size <= std::numeric_limits<uint32_t>::max() - rcap,
                 "Wavefront multi-domain side ring buffer capacity overflow.");
    plan.side_ring_size += rcap;
    return q;
}

}// namespace

bool wavefront_multidomain_is_field_omitted(
    const WavefrontMultiDomainPlan &plan,
    size_t dom_id,
    size_t field_index,
    bool soa) noexcept {
    if (!soa || dom_id == 0u || dom_id >= plan.domains.size()) { return false; }
    const auto &dom = plan.domains[dom_id];
    return dom.layout.is_field_omitted(field_index) ||
           (field_index < dom.layout.field_strides.size() &&
            dom.layout.field_strides[field_index] == 0u);
}

WavefrontResolvedField wavefront_multidomain_resolve_field(
    const WavefrontMultiDomainPlan &plan,
    const CoroGraph &graph,
    size_t dom_id,
    size_t field_index,
    bool soa) noexcept {
    WavefrontResolvedField res;
    size_t cur_d = dom_id;
    size_t cur_f = field_index;
    while (wavefront_multidomain_is_field_omitted(plan, cur_d, cur_f, soa)) {
        const auto &dom = plan.domains[cur_d];
        LUISA_ASSERT(dom.owner_spawn_edge_idx < graph.spawn_edge_count() &&
                         dom.owner_job_idx < graph.spawn_edge(dom.owner_spawn_edge_idx).jobs.size() &&
                         dom.parent_slot_field.has_value(),
                     "Omitted coroutine field {} in domain {} has no joined parent mapping.",
                     cur_f, cur_d);
        const auto &jg = graph.spawn_edge(dom.owner_spawn_edge_idx).jobs[dom.owner_job_idx];
        bool found = false;
        for (const auto &m : jg.shared_read_mappings) {
            if (m.child_field_index == cur_f) {
                res.hop_domains.emplace_back(cur_d);
                cur_f = m.parent_field_index;
                cur_d = dom.parent_domain_id;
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

luisa::vector<size_t> wavefront_multidomain_filter_store_fields(
    const WavefrontMultiDomainPlan &plan,
    size_t dom_id,
    bool soa,
    luisa::span<const size_t> fields,
    luisa::span<const size_t> exclude) noexcept {
    luisa::vector<size_t> out;
    out.reserve(fields.size());
    for (size_t f : fields) {
        if (dom_id > 0u && f < CoroFrameDesc::reserved_field_count) { continue; }
        if (wavefront_multidomain_is_field_omitted(plan, dom_id, f, soa)) { continue; }
        if (std::find(exclude.begin(), exclude.end(), f) != exclude.end()) { continue; }
        md_append_unique(out, f);
    }
    md_sort_unique(out);
    return out;
}

WavefrontMultiDomainPlan build_wavefront_multidomain_plan(
    const CoroGraph &graph,
    const CoroFrameDesc &root_frame,
    const WavefrontCoroSchedulerConfig &config,
    bool disable_packed_soa,
    size_t d0_ext_stage_count) noexcept {
    WavefrontMultiDomainPlan plan;
    const size_t total_nodes = graph.node_count();
    if (graph.spawn_edge_count() == 0u) {
        plan.has_spawn = false;
        plan.domain0_node_count = static_cast<uint32_t>(total_nodes);
        return plan;
    }

    plan.has_spawn = true;
    const size_t G = graph.frame_domain_count();
    LUISA_ASSERT(G >= 2u, "Multi-domain Wavefront plan requires at least two FrameDomains.");

    // Verify domain 0 nodes occupy a contiguous prefix [0, nc0).
    size_t nc0 = 0u;
    while (nc0 < total_nodes && graph.node(nc0).domain_id == 0u) {
        ++nc0;
    }
    for (size_t ni = nc0; ni < total_nodes; ++ni) {
        LUISA_ASSERT(graph.node(ni).domain_id != 0u,
                     "Domain 0 nodes must form a contiguous prefix [0, nc0) in CoroGraph.");
    }
    plan.domain0_node_count = static_cast<uint32_t>(nc0);

    plan.domains.resize(G);
    for (size_t d = 0u; d < G; ++d) {
        const auto &fd = graph.frame_domain(d);
        auto &dom = plan.domains[d];
        dom.frame_desc = (d == 0u) ? root_frame : fd.frame_desc;
        dom.depth = static_cast<uint32_t>(fd.depth);
        dom.entry_node_index = fd.entry_node_index;
        dom.parent_slot_field = fd.parent_slot_field;
        dom.capacity = (d == 0u) ?
                           config.thread_count :
                           (config.child_frame_capacity != 0u ?
                                config.child_frame_capacity :
                                config.thread_count);
        LUISA_ASSERT(dom.capacity != 0u,
                     "Wavefront domain {} capacity must be positive.", d);
        plan.max_depth = std::max(plan.max_depth, dom.depth);
        if (d > 0u) {
            plan.max_side_capacity = std::max(plan.max_side_capacity, dom.capacity);
        }
    }

    for (size_t se_i = 0u; se_i < graph.spawn_edge_count(); ++se_i) {
        const auto &se = graph.spawn_edge(se_i);
        plan.max_jobs_per_site = std::max(plan.max_jobs_per_site, static_cast<uint32_t>(se.jobs.size()));
        for (size_t ji = 0u; ji < se.jobs.size(); ++ji) {
            const auto &jg = se.jobs[ji];
            auto &cdom = plan.domains[jg.child_domain_id];
            cdom.parent_domain_id = se.parent_domain_id;
            cdom.owner_spawn_edge_idx = se_i;
            cdom.owner_job_idx = ji;
            if (se.parent_domain_id == 0u && jg.is_joined && cdom.parent_slot_field.has_value()) {
                plan.d0_direct_joined_children.emplace_back(static_cast<uint32_t>(jg.child_domain_id));
            }
        }
    }
    for (size_t je_i = 0u; je_i < graph.join_edge_count(); ++je_i) {
        const auto &je = graph.join_edge(je_i);
        plan.domains[je.child_domain_id].owner_join_edge_idx = je_i;
    }
    for (size_t d = 0u; d < G; ++d) {
        size_t cur = d;
        while (cur > 0u) {
            plan.domains[d].ancestor_chain.emplace_back(cur);
            cur = plan.domains[cur].parent_domain_id;
        }
        plan.domains[d].ancestor_chain.emplace_back(0u);
    }

    // Map boundaries to owning domains and collect per-domain extension-bound fields.
    plan.boundary_domains.reserve(graph.boundary_count());
    luisa::vector<luisa::vector<size_t>> boundary_fields_per_domain(G);
    for (size_t bi = 0u; bi < graph.boundary_count(); ++bi) {
        const auto &b = graph.boundary(bi);
        const size_t d = graph.node(b.from_index).domain_id;
        plan.boundary_domains.emplace_back(d);
        auto &bf = boundary_fields_per_domain[d];
        for (const auto &acc : b.bindings) {
            for (const auto &p : acc.pieces()) { md_append_unique(bf, p.field_index); }
        }
        for (const auto &st : b.stages) {
            for (size_t f : st.use.slots) { md_append_unique(bf, f); }
            for (size_t f : st.def.slots) { md_append_unique(bf, f); }
            for (size_t f : st.reconstruct_slots) { md_append_unique(bf, f); }
            for (size_t f : st.required_def.slots) { md_append_unique(bf, f); }
            for (size_t f : st.rmw_slots) { md_append_unique(bf, f); }
        }
    }

    // Compute per-domain IO plans and reserved identity requirements bottom-up.
    for (size_t d = 0u; d < G; ++d) {
        auto &dom = plan.domains[d];
        dom.io_plan = coro_frame_make_io_plan(
            graph, dom.frame_desc.frame_field_count(),
            {.externalize_target_token = (d == 0u)}, d);
        for (size_t r = 0u; r < CoroFrameDesc::reserved_field_count; ++r) {
            if (d > 0u && r == 6u) { continue; }
            for (size_t ni = 0u; ni < total_nodes; ++ni) {
                if (graph.node(ni).domain_id != d) { continue; }
                const auto &in_f = dom.io_plan.input_fields[ni];
                const auto &rel_f = dom.io_plan.relocation_fields[ni];
                if (std::find(in_f.begin(), in_f.end(), r) != in_f.end() ||
                    std::find(rel_f.begin(), rel_f.end(), r) != rel_f.end()) {
                    dom.needed_reserved[r] = true;
                    break;
                }
            }
            const auto &bf = boundary_fields_per_domain[d];
            if (std::find(bf.begin(), bf.end(), r) != bf.end()) {
                dom.needed_reserved[r] = true;
            }
            if (!dom.needed_reserved[r]) {
                for (size_t bi = 0u; bi < graph.boundary_count(); ++bi) {
                    if (plan.boundary_domains[bi] != d) { continue; }
                    const auto &b = graph.boundary(bi);
                    if (std::find(b.source_store.slots.begin(), b.source_store.slots.end(), r) !=
                            b.source_store.slots.end() ||
                        std::find(b.target_live.slots.begin(), b.target_live.slots.end(), r) !=
                            b.target_live.slots.end()) {
                        dom.needed_reserved[r] = true;
                        break;
                    }
                }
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
    plan.d0_needed_reserved = plan.domains[0].needed_reserved;
    plan.d0_needed_reserved[6u] = true;

    // Collect domain 0 standalone fields (read/written by child domains) and
    // stolen-job preserved fields (shared_read + sibling writebacks).
    for (size_t r = 0u; r < CoroFrameDesc::reserved_field_count; ++r) {
        if (plan.d0_needed_reserved[r]) {
            md_append_unique(plan.d0_extra_standalone_fields, r);
        }
    }
    for (size_t se_i = 0u; se_i < graph.spawn_edge_count(); ++se_i) {
        const auto &se = graph.spawn_edge(se_i);
        if (se.parent_domain_id != 0u) { continue; }
        if (se.join_counter_field) {
            md_append_unique(plan.d0_extra_standalone_fields, *se.join_counter_field);
        }
        for (const auto &jg : se.jobs) {
            for (const auto &m : jg.shared_read_mappings) {
                md_append_unique(plan.d0_extra_standalone_fields, m.parent_field_index);
                if (se.has_stolen_job) {
                    md_append_unique(plan.d0_stolen_preserve_fields, m.parent_field_index);
                }
            }
            for (const auto &m : jg.seed_mappings) {
                md_append_unique(plan.d0_extra_standalone_fields, m.parent_field_index);
            }
        }
    }
    for (size_t je_i = 0u; je_i < graph.join_edge_count(); ++je_i) {
        const auto &je = graph.join_edge(je_i);
        if (je.parent_domain_id == 0u) {
            for (const auto &wb : je.writeback_mappings) {
                md_append_unique(plan.d0_extra_standalone_fields, wb.parent_field_index);
                md_append_unique(plan.d0_stolen_preserve_fields, wb.parent_field_index);
            }
        }
    }
    md_sort_unique(plan.d0_extra_standalone_fields);
    md_sort_unique(plan.d0_stolen_preserve_fields);

    // Build child-domain (d >= 1) omitted shared_read flags and storage layouts.
    // Domain 0's layout is constructed in WavefrontCoroScheduler alongside hint
    // fields and compact_token settings using d0_extra_standalone_fields.
    for (size_t d = 1u; d < G; ++d) {
        auto &dom = plan.domains[d];
        const auto &desc = dom.frame_desc;
        const size_t fc = desc.frame_field_count();
        dom.omitted_field_flags.assign(fc, 0u);
        luisa::vector<size_t> omitted_fields;

        const auto *owner_jg =
            (dom.owner_spawn_edge_idx < graph.spawn_edge_count() &&
             dom.owner_job_idx < graph.spawn_edge(dom.owner_spawn_edge_idx).jobs.size()) ?
                &graph.spawn_edge(dom.owner_spawn_edge_idx).jobs[dom.owner_job_idx] :
                nullptr;
        const auto *owner_je =
            dom.owner_join_edge_idx < graph.join_edge_count() ?
                &graph.join_edge(dom.owner_join_edge_idx) :
                nullptr;

        if (owner_jg != nullptr && owner_jg->is_joined) {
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
                    md_append_unique(omitted_fields, m.child_field_index);
                    if (m.child_field_index < fc) {
                        dom.omitted_field_flags[m.child_field_index] = 1u;
                    }
                }
            }
        }
        md_sort_unique(omitted_fields);

        luisa::vector<size_t> standalone;
        for (size_t r = 0u; r < CoroFrameDesc::reserved_field_count - 1u; ++r) {
            if (dom.needed_reserved[r]) { md_append_unique(standalone, r); }
        }
        if (dom.parent_slot_field) { md_append_unique(standalone, *dom.parent_slot_field); }
        for (size_t se_i = 0u; se_i < graph.spawn_edge_count(); ++se_i) {
            const auto &se = graph.spawn_edge(se_i);
            if (se.parent_domain_id != d) { continue; }
            if (se.join_counter_field) { md_append_unique(standalone, *se.join_counter_field); }
            for (const auto &jg : se.jobs) {
                for (const auto &m : jg.shared_read_mappings) {
                    md_append_unique(standalone, m.parent_field_index);
                }
                for (const auto &m : jg.seed_mappings) {
                    md_append_unique(standalone, m.parent_field_index);
                }
            }
        }
        for (size_t je_i = 0u; je_i < graph.join_edge_count(); ++je_i) {
            const auto &je = graph.join_edge(je_i);
            if (je.parent_domain_id == d) {
                for (const auto &wb : je.writeback_mappings) {
                    md_append_unique(standalone, wb.parent_field_index);
                }
            }
            if (je.child_domain_id == d) {
                for (const auto &wb : je.writeback_mappings) {
                    md_append_unique(standalone, wb.child_field_index);
                }
            }
        }
        if (owner_jg != nullptr) {
            for (const auto &m : owner_jg->seed_mappings) {
                md_append_unique(standalone, m.child_field_index);
            }
            for (const auto &m : owner_jg->shared_read_mappings) {
                if (m.child_field_index < fc && dom.omitted_field_flags[m.child_field_index] == 0u) {
                    md_append_unique(standalone, m.child_field_index);
                }
            }
        }
        for (size_t f : boundary_fields_per_domain[d]) {
            md_append_unique(standalone, f);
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
        for (size_t ni = 0u; ni < total_nodes; ++ni) {
            if (graph.node(ni).domain_id != d) { continue; }
            push_non_empty(dom.io_plan.input_fields[ni]);
            push_non_empty(dom.io_plan.relocation_fields[ni]);
            for (const auto &out_vec : dom.io_plan.transition_output_fields[ni]) {
                push_non_empty(out_vec);
            }
        }
        for (size_t bi = 0u; bi < graph.boundary_count(); ++bi) {
            if (plan.boundary_domains[bi] == d) {
                push_non_empty(graph.boundary(bi).source_store.slots);
            }
        }
        if (!standalone.empty()) {
            active_sets.emplace_back(standalone);
        }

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

    // Allocate side-domain ring queues for domains 1..G-1.
    for (size_t d = 1u; d < G; ++d) {
        const auto &fq = md_add_side_queue(
            plan, WavefrontSideQueueInfo::Kind::free_pool,
            static_cast<uint32_t>(d), d);
        plan.domains[d].free_queue_id = fq.tail_index;
    }

    plan.nodes.resize(total_nodes);
    for (size_t ni = 0u; ni < total_nodes; ++ni) {
        const auto &gn = graph.node(ni);
        const size_t d = gn.domain_id;
        auto &sn = plan.nodes[ni];
        sn.domain_id = static_cast<uint32_t>(d);
        sn.block_size = config.execution_block_size;
        sn.is_runnable =
            ni != plan.domains[d].entry_node_index &&
            gn.role == CoroGraph::Node::Role::continuation;
        if (d > 0u && sn.is_runnable) {
            const auto &nq = md_add_side_queue(
                plan, WavefrontSideQueueInfo::Kind::node,
                static_cast<uint32_t>(d), ni);
            sn.side_queue_id = nq.tail_index;
        }
    }
    for (const auto &ov : config.continuation_block_sizes) {
        if (const auto *node = graph.node_by_name(ov.continuation)) {
            if (node->domain_id > 0u && node->index < total_nodes && plan.nodes[node->index].is_runnable) {
                LUISA_ASSERT(ov.execution_block_size >= 32u && ov.execution_block_size <= 1024u &&
                                 ov.execution_block_size % 32u == 0u,
                             "Wavefront continuation '{}' block size {} must be a multiple of 32 in [32, 1024].",
                             ov.continuation, ov.execution_block_size);
                plan.nodes[node->index].block_size = ov.execution_block_size;
            }
        }
    }

    // Allocate domain-0 virtual spawn tokens & child-domain spawner ring queues.
    plan.domain0_spawn_queue_base = static_cast<uint32_t>(nc0 + d0_ext_stage_count);
    uint32_t next_d0_q = plan.domain0_spawn_queue_base;
    auto alloc_d0_spawn_q = [&](bool passive, uint32_t admit_site, uint32_t join_arrive_site,
                                luisa::vector<size_t> reloc_fields) -> uint32_t {
        const uint32_t qid = next_d0_q++;
        plan.d0_spawn_queue_is_passive.emplace_back(passive ? uint8_t{1u} : uint8_t{0u});
        plan.d0_spawn_queue_admit_site.emplace_back(admit_site);
        plan.d0_spawn_queue_join_arrive_site.emplace_back(join_arrive_site);
        md_append_unique(reloc_fields, 6u);
        for (size_t r = 0u; r < CoroFrameDesc::reserved_field_count - 1u; ++r) {
            if (plan.d0_needed_reserved[r]) { md_append_unique(reloc_fields, r); }
        }
        for (size_t f : plan.d0_stolen_preserve_fields) {
            md_append_unique(reloc_fields, f);
        }
        md_sort_unique(reloc_fields);
        plan.d0_spawn_queue_relocation_fields.emplace_back(std::move(reloc_fields));
        return qid;
    };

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
        site.join_wait_node_index = se.join_wait_node_index;
        site.spawn_token = static_cast<uint32_t>(se.spawn_token);
        site.join_token = se.join_token ? static_cast<uint32_t>(*se.join_token) : 0u;
        site.is_joined = se.is_joined;
        site.has_stolen_job = se.has_stolen_job;
        site.needs_join_counter = se.is_joined || se.has_stolen_job;

        if (site.needs_join_counter) {
            site.join_counter_offset = jc_offset;
            jc_offset += plan.domains[site.parent_domain_id].capacity;
        }
        uint32_t joined_children = 0u;
        site.child_heads_offset = ch_offset;
        ch_offset += static_cast<uint32_t>(se.jobs.size());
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
                md_append_unique(site.sibling_wb_parent_fields, wb.parent_field_index);
            }
        }

        if (site.parent_domain_id == 0u) {
            const size_t admit_target = site.has_stolen_job ?
                                            *site.stolen_entry_node_index :
                                            site.after_spawn_node_index;
            luisa::vector<size_t> admit_reloc =
                plan.domains[0].io_plan.relocation_fields[admit_target];
            if (se.join_counter_field) { md_append_unique(admit_reloc, *se.join_counter_field); }
            for (const auto &jg : se.jobs) {
                for (const auto &m : jg.shared_read_mappings) {
                    md_append_unique(admit_reloc, m.parent_field_index);
                }
                for (const auto &m : jg.seed_mappings) {
                    md_append_unique(admit_reloc, m.parent_field_index);
                }
            }
            site.d0_admit_token = alloc_d0_spawn_q(
                false, static_cast<uint32_t>(se_i), kWavefrontInvalidQueue, std::move(admit_reloc));

            if (site.is_joined) {
                luisa::vector<size_t> join_reloc =
                    plan.domains[0].io_plan.relocation_fields[site.after_spawn_node_index];
                for (const auto &jg : se.jobs) {
                    for (const auto &m : jg.shared_read_mappings) {
                        md_append_unique(join_reloc, m.parent_field_index);
                    }
                }
                for (size_t f : site.sibling_wb_parent_fields) {
                    md_append_unique(join_reloc, f);
                }
                if (site.has_stolen_job) {
                    site.d0_join_arrive_token = alloc_d0_spawn_q(
                        false, kWavefrontInvalidQueue, static_cast<uint32_t>(se_i), join_reloc);
                }
                site.d0_join_wait_token = alloc_d0_spawn_q(
                    true, kWavefrontInvalidQueue, kWavefrontInvalidQueue, std::move(join_reloc));
            }
        } else {
            const auto &sq = md_add_side_queue(
                plan, WavefrontSideQueueInfo::Kind::spawner,
                site.parent_domain_id, se_i);
            site.side_spawner_queue_id = sq.tail_index;
        }
    }
    plan.domain0_spawn_queue_count = next_d0_q - plan.domain0_spawn_queue_base;
    plan.total_join_counter_slots = jc_offset;
    plan.total_spawn_jobs = ch_offset;

    // Allocate side-domain extension queues (domain_id >= 1).
    for (size_t bi = 0u; bi < graph.boundary_count(); ++bi) {
        const size_t d = plan.boundary_domains[bi];
        if (d == 0u) { continue; }
        const auto &b = graph.boundary(bi);
        for (size_t si = 0u; si < b.stages.size(); ++si) {
            const size_t side_stage_idx = plan.side_ext_stages.size();
            const auto &eq = md_add_side_queue(
                plan, WavefrontSideQueueInfo::Kind::extension,
                static_cast<uint32_t>(d), side_stage_idx);
            plan.side_ext_stages.emplace_back(WavefrontMultiDomainPlan::SideExtStagePlan{
                .boundary_index = bi,
                .stage_index_in_boundary = si,
                .domain_id = static_cast<uint32_t>(d),
                .depth = plan.domains[d].depth,
                .queue_id = eq.tail_index});
        }
    }

    return plan;
}

}// namespace luisa::compute::coro::detail
