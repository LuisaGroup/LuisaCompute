#include <luisa/coro/schedulers/detail/wavefront_multidomain.h>
#include <luisa/coro/schedulers/wavefront.h>

#include <algorithm>
#include <cstdlib>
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

WavefrontCoroBufferSpec build_wavefront_coro_buffer_spec(
    const WavefrontCoroBufferSpecInput &in) noexcept {
    WavefrontCoroBufferSpec spec;
    spec.frame_buffer_bytes = in.d0_frame_bytes;
    spec.usage.frame_bytes = static_cast<uint64_t>(spec.frame_buffer_bytes);

    if (in.md_plan.has_spawn) {
        const size_t G = in.md_plan.domains.size();
        spec.side_frame_buffer_bytes.assign(G, 0u);
        for (size_t d = 1u; d < G; ++d) {
            const size_t bytes = std::max<size_t>(in.md_plan.domains[d].layout.size_bytes, 16u);
            spec.side_frame_buffer_bytes[d] = bytes;
            spec.usage.frame_bytes = coro_saturating_add(
                spec.usage.frame_bytes, static_cast<uint64_t>(bytes));
        }
        spec.side_ring_slots_count = std::max<size_t>(in.md_plan.side_ring_size, 1u);
        spec.side_tails_count = std::max<size_t>(in.md_plan.side_queues.size(), 1u);
        spec.spawn_join_counters_count =
            std::max<size_t>(in.md_plan.total_join_counter_slots, 1u);
        spec.d0_slot_reloc_count = in.thread_count;
        spec.side_ext_scratch_indices_count =
            std::max<size_t>(in.md_plan.max_side_capacity, 1u);
        spec.side_admit_child_heads_count =
            std::max<size_t>(in.md_plan.total_spawn_jobs, 1u);
        if (in.has_side_ext) {
            spec.side_ext_route_buffer_count = std::max<size_t>(in.boundary_count, 1u);
        }
    }

    spec.resume_index_count = in.thread_count;
    if (in.incremental_continuation_counts) {
        spec.identity_index_count = in.thread_count;
    }
    spec.resume_count_count = in.total_token_count;
    spec.resume_offset_count = in.total_token_count;
    spec.global_buffer_count = 2u;
    if (in.has_d0_ext) {
        spec.extension_route_buffer_count = in.boundary_count;
    }
    spec.async_slot_source_queue_count = in.async_slot_count;
    if (in.use_sort) {
        spec.sort_index_count = in.thread_count;
        spec.sort_key_count = in.thread_count;
        spec.sort_temp_max_digit = in.sort_max_digit;
    }
    spec.compact_reloc_count = in.compact_reloc_count;
    if (in.any_filtered_advance) {
        const WavefrontAdvanceFilters filters{in.has_d0_ext, in.has_side_ext};
        spec.advance_ready_flags_count = filters.ready_count(
            in.thread_count, in.md_plan.max_side_capacity);
    }

    const auto add_bytes = [&](uint64_t bytes) noexcept {
        spec.usage.other_resident_bytes =
            coro_saturating_add(spec.usage.other_resident_bytes, bytes);
    };
    const auto add_u32 = [&](size_t count) noexcept {
        add_bytes(static_cast<uint64_t>(count) * sizeof(uint));
    };
    add_u32(spec.side_ring_slots_count);
    add_u32(spec.side_tails_count);
    add_u32(spec.spawn_join_counters_count);
    add_u32(spec.d0_slot_reloc_count);
    add_u32(spec.side_ext_scratch_indices_count);
    add_u32(spec.side_admit_child_heads_count);
    add_u32(spec.side_ext_route_buffer_count);
    add_u32(spec.resume_index_count);
    add_u32(spec.identity_index_count);
    add_u32(spec.resume_count_count);
    add_u32(spec.resume_offset_count);
    add_u32(spec.global_buffer_count);
    add_u32(spec.extension_route_buffer_count);
    add_u32(spec.async_slot_source_queue_count);
    add_u32(spec.sort_index_count);
    add_u32(spec.sort_key_count);
    add_u32(spec.sort_key_count);
    if (in.use_sort) {
        add_bytes(radix_sort::temp_storage::required_bytes(
            in.thread_count, spec.sort_temp_max_digit));
    }
    add_bytes(static_cast<uint64_t>(spec.compact_reloc_count) * sizeof(uint4));
    add_u32(spec.advance_ready_flags_count);

    if (in.md_plan.has_spawn && in.has_side_ext && in.global_async_max_slots > 0u &&
        !in.side_async_stages.empty()) {
        spec.usage.dispatch_transient_peak_bytes =
            coro_compute_async_transient_peak_bytes(
                in.side_async_stages, in.side_async_domain_caps, in.global_async_max_slots);
    }
    return spec;
}

CoroSchedulerDeviceMemoryUsage quote_wavefront_coro_device_memory(
    luisa::string_view backend_name,
    uint device_warp_size,
    const CoroGraph &graph,
    const CoroFrameDesc &root_frame,
    const WavefrontCoroSchedulerConfig &config,
    bool assume_filtered_advance,
    bool assume_side_blocking_async) noexcept {
    const auto *disable_packed_env = std::getenv("LUISA_CORO_DISABLE_PACKED_SOA");
    const bool disable_packed =
        disable_packed_env != nullptr &&
        disable_packed_env[0] == '1' && disable_packed_env[1] == '\0';

    size_t d0_ext_stage_count = 0u;
    for (const auto &b : graph.boundaries()) {
        if (graph.node(b.from_index).domain_id == 0u) {
            d0_ext_stage_count += b.stages.size();
        }
    }
    const auto md_plan = build_wavefront_multidomain_plan(
        graph, root_frame, config, disable_packed, d0_ext_stage_count);
    const bool has_spawn = md_plan.has_spawn;
    const size_t nc = static_cast<size_t>(md_plan.domain0_node_count);

    auto frame_io_plan = has_spawn ?
                             md_plan.domains[0].io_plan :
                             coro_frame_make_io_plan(
                                 graph, root_frame.frame_field_count(),
                                 {.externalize_target_token = true});
    if (has_spawn) {
        for (size_t r = 0u; r < CoroFrameDesc::reserved_field_count - 1u; ++r) {
            if (!md_plan.d0_needed_reserved[r]) { continue; }
            for (size_t t = 1u; t < nc; ++t) {
                if (!frame_io_plan.transition_output_fields[0u][t].empty()) {
                    coro_frame_append_unique(frame_io_plan.transition_output_fields[0u][t], r);
                    luisa::sort(frame_io_plan.transition_output_fields[0u][t].begin(),
                                frame_io_plan.transition_output_fields[0u][t].end());
                }
                coro_frame_append_unique(frame_io_plan.relocation_fields[t], r);
            }
        }
        for (size_t f : md_plan.d0_stolen_preserve_fields) {
            for (size_t t = 1u; t < nc; ++t) {
                coro_frame_append_unique(frame_io_plan.relocation_fields[t], f);
            }
        }
        for (size_t t = 1u; t < nc; ++t) {
            luisa::sort(frame_io_plan.relocation_fields[t].begin(),
                        frame_io_plan.relocation_fields[t].end());
        }
    }

    luisa::vector<luisa::vector<luisa::vector<size_t>>> route_source_stores(nc);
    luisa::vector<luisa::vector<size_t>> queue_relocation_fields = frame_io_plan.relocation_fields;
    queue_relocation_fields.resize(nc);
    const uint d0_ext_queue_end = static_cast<uint>(nc + d0_ext_stage_count);
    const uint queue_count = d0_ext_queue_end + md_plan.domain0_spawn_queue_count;
    queue_relocation_fields.reserve(queue_count);

    for (const auto &boundary : graph.boundaries()) {
        if (boundary.stages.empty()) { continue; }
        const size_t b_dom = has_spawn ? md_plan.boundary_domains[boundary.index] : 0u;
        if (b_dom != 0u) { continue; }
        auto src_store = boundary.source_store.slots;
        if (boundary.from_index == graph.entry_index()) {
            for (auto f : frame_io_plan.relocation_fields[boundary.to_index]) {
                if (f < CoroFrameDesc::reserved_field_count - 1u) {
                    coro_frame_append_unique(src_store, f);
                }
            }
        }
        coro_frame_append_unique(src_store, 6u);
        luisa::sort(src_store.begin(), src_store.end());
        route_source_stores[boundary.from_index].emplace_back(std::move(src_store));
        for (const auto &stage : boundary.stages) {
            auto fields = stage.live_in.slots;
            for (auto f : frame_io_plan.relocation_fields[boundary.to_index]) {
                if (f < CoroFrameDesc::reserved_field_count - 1u) {
                    coro_frame_append_unique(fields, f);
                }
            }
            coro_frame_append_unique(fields, 6u);
            luisa::sort(fields.begin(), fields.end());
            queue_relocation_fields.emplace_back(std::move(fields));
        }
    }
    if (has_spawn) {
        for (const auto &reloc : md_plan.d0_spawn_queue_relocation_fields) {
            queue_relocation_fields.emplace_back(reloc);
        }
    }

    const bool has_d0_ext = d0_ext_stage_count != 0u;
    const bool has_side_ext = has_spawn && !md_plan.side_ext_stages.empty();
    uint effective_async_slots = config.max_async_in_flight_batches;
    if (const auto *raw_slots = std::getenv("LUISA_CORO_ASYNC_MAX_SLOTS")) {
        char *end = nullptr;
        const auto parsed = std::strtoul(raw_slots, &end, 10);
        if (end != raw_slots && *end == '\0' && parsed >= 1ul && parsed <= 8ul) {
            effective_async_slots = static_cast<uint>(parsed);
        }
    }
    const uint clamped_async_slots = std::clamp<uint>(effective_async_slots, 1u, 8u);
    const uint global_async_max_slots =
        (!has_d0_ext && !has_side_ext) ? 0u : clamped_async_slots;
    const uint async_slot_count = has_d0_ext ? clamped_async_slots : 0u;
    const uint total_token_count = queue_count + async_slot_count;

    // Resolve hint sort availability identically to WavefrontCoroScheduler::_create_shader.
    size_t valid_hints = 0u;
    for (const auto &name : config.hint_fields) {
        if (const auto *node = graph.node_by_name(name)) {
            if (node->index != 0u && node->index < nc) { ++valid_hints; }
        }
    }
    size_t hint_field_index = static_cast<size_t>(-1);
    if (valid_hints != 0u) {
        for (size_t i = 0u; i < root_frame.frame_field_count(); ++i) {
            if (root_frame.frame_field_name(i) == "coro_hint") {
                hint_field_index = i;
                break;
            }
        }
        if (hint_field_index == static_cast<size_t>(-1) ||
            root_frame.frame_field_type(hint_field_index) != Type::of<uint>()) {
            valid_hints = 0u;
            hint_field_index = static_cast<size_t>(-1);
        }
    }
    uint hint_key_range = 0u;
    if (valid_hints != 0u) {
        uint partition_count = 1u;
        if (config.hint_partition_size != 0u) {
            partition_count =
                config.thread_count / config.hint_partition_size +
                static_cast<uint>(config.thread_count % config.hint_partition_size != 0u);
        }
        hint_key_range = static_cast<uint>(
            static_cast<uint64_t>(std::max(config.hint_range, 1u)) * partition_count);
        if (hint_key_range > radix_sort::hist_block_size &&
            device_warp_size != radix_sort::warp_size) {
            valid_hints = 0u;
        }
    }
    const bool has_hint_sort = valid_hints != 0u;
    const bool use_token_sort =
        config.gather_by_sorting && !config.incremental_continuation_counts;
    const bool use_sort = use_token_sort || has_hint_sort;
    const uint sort_max_digit = std::max<uint>(
        total_token_count,
        std::min<uint>(hint_key_range, radix_sort::hist_block_size));

    CoroFrameStorageLayout frame_layout;
    if (!config.global_memory_soa) {
        frame_layout = CoroFrameStorageLayout::make_aos(root_frame, config.thread_count);
    } else if (disable_packed) {
        frame_layout = CoroFrameStorageLayout::make_runtime_soa(root_frame, config.thread_count);
    } else {
        luisa::vector<size_t> standalone_fields{6u};
        if (has_hint_sort && hint_field_index != static_cast<size_t>(-1)) {
            coro_frame_append_unique(standalone_fields, hint_field_index);
        }
        if (has_spawn) {
            for (size_t f : md_plan.d0_extra_standalone_fields) {
                coro_frame_append_unique(standalone_fields, f);
            }
        }
        luisa::vector<luisa::vector<size_t>> active_field_sets;
        for (size_t i = 1u; i < nc; ++i) {
            if (!frame_io_plan.input_fields[i].empty()) {
                active_field_sets.emplace_back(frame_io_plan.input_fields[i]);
            }
        }
        for (size_t s = 0u; s < nc; ++s) {
            for (size_t t = 0u; t < frame_io_plan.transition_output_fields[s].size(); ++t) {
                const auto &out = frame_io_plan.transition_output_fields[s][t];
                if (!out.empty()) { active_field_sets.emplace_back(out); }
            }
            for (const auto &ss : route_source_stores[s]) {
                if (!ss.empty()) { active_field_sets.emplace_back(ss); }
            }
        }
        for (size_t q = 1u; q < queue_relocation_fields.size(); ++q) {
            if (!queue_relocation_fields[q].empty()) {
                active_field_sets.emplace_back(queue_relocation_fields[q]);
            }
        }
        for (const auto &boundary : graph.boundaries()) {
            if (boundary.stages.empty()) { continue; }
            if (has_spawn && md_plan.boundary_domains[boundary.index] != 0u) { continue; }
            for (const auto &stage : boundary.stages) {
                if (!stage.reconstruct_slots.empty()) {
                    active_field_sets.emplace_back(stage.reconstruct_slots);
                }
                if (!stage.def.slots.empty()) {
                    active_field_sets.emplace_back(stage.def.slots);
                }
                if (!stage.required_def.slots.empty()) {
                    active_field_sets.emplace_back(stage.required_def.slots);
                }
            }
            for (const auto &binding : boundary.bindings) {
                auto slots = binding.reconstruct_slots();
                if (slots.size() == 1u) {
                    coro_frame_append_unique(standalone_fields, slots.front());
                } else if (!slots.empty()) {
                    active_field_sets.emplace_back(slots.begin(), slots.end());
                }
            }
        }
        if (has_spawn && !md_plan.d0_extra_standalone_fields.empty()) {
            active_field_sets.emplace_back(md_plan.d0_extra_standalone_fields);
        }
        const bool compact_token_byte = config.compact_token &&
            backend_name == "cuda" && total_token_count <= 255u;
        frame_layout = CoroFrameStorageLayout::make_packed_runtime_soa(
            root_frame, config.thread_count,
            luisa::span<const luisa::vector<size_t>>{active_field_sets},
            luisa::span<const size_t>{standalone_fields},
            compact_token_byte, config.frame_pack_min_jaccard_pct);
    }

    auto relocation_partition = coro_frame_partition_relocation_fields(
        std::move(queue_relocation_fields),
        config.global_memory_soa ? &frame_layout : nullptr);
    auto reloc_table_plan = coro_frame_make_relocation_table_plan(
        &root_frame, frame_layout, config.global_memory_soa,
        relocation_partition.residual_fields);
    const size_t compact_reloc_count =
        reloc_table_plan.has_ops() ? reloc_table_plan.table.size() : 0u;

    luisa::vector<luisa::string> adom_names;
    luisa::vector<uint> adom_caps;
    luisa::vector<CoroAsyncTransientStageInfo> side_async_stages;
    if (has_side_ext && global_async_max_slots > 0u) {
        for (size_t si = 0u; si < md_plan.side_ext_stages.size(); ++si) {
            const auto &sp = md_plan.side_ext_stages[si];
            const auto &st = graph.boundary(sp.boundary_index).stages[sp.stage_index_in_boundary];
            if (!assume_side_blocking_async && !st.is_blocking_async()) { continue; }
            luisa::string name = !st.async_domain.empty() ?
                                     st.async_domain :
                                     luisa::format("__side_stage_{}", si);
            auto it = std::find(adom_names.begin(), adom_names.end(), name);
            size_t adom = 0u;
            if (it == adom_names.end()) {
                adom = adom_names.size();
                adom_names.emplace_back(std::move(name));
                adom_caps.emplace_back(std::max<uint>(1u, global_async_max_slots));
            } else {
                adom = static_cast<size_t>(it - adom_names.begin());
            }
            side_async_stages.push_back(CoroAsyncTransientStageInfo{
                .frame_domain_id = sp.domain_id,
                .domain_buffer_bytes =
                    static_cast<uint64_t>(md_plan.domains[sp.domain_id].capacity) * sizeof(uint),
                .async_domain_index = adom});
        }
    }

    const bool any_filtered = assume_filtered_advance && (has_d0_ext || has_side_ext);
    return build_wavefront_coro_buffer_spec(WavefrontCoroBufferSpecInput{
               .md_plan = md_plan,
               .d0_frame_bytes = frame_layout.size_bytes,
               .thread_count = config.thread_count,
               .incremental_continuation_counts = config.incremental_continuation_counts,
               .total_token_count = total_token_count,
               .boundary_count = graph.boundary_count(),
               .has_d0_ext = has_d0_ext,
               .has_side_ext = has_side_ext,
               .async_slot_count = async_slot_count,
               .use_sort = use_sort,
               .sort_max_digit = sort_max_digit,
               .compact_reloc_count = compact_reloc_count,
               .any_filtered_advance = any_filtered,
               .side_async_stages = side_async_stages,
               .side_async_domain_caps = adom_caps,
               .global_async_max_slots = global_async_max_slots})
        .usage;
}

}// namespace luisa::compute::coro::detail
