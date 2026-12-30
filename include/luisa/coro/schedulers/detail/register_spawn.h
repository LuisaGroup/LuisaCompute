//
// Synchronous in-register $await / $async execution helper for register-resident
// coroutine schedulers (StateMachine, PersistentThreads, Fused).
//

#pragma once

#include <algorithm>
#include <type_traits>

#include <luisa/core/logging.h>
#include <luisa/coro/coro_frame_storage.h>
#include <luisa/coro/coro_graph.h>
#include <luisa/dsl/coro_frame.h>
#include <luisa/dsl/sugar.h>

namespace luisa::compute::coro::detail {

/// A scheduler that spills its parent between continuations but runs the
/// children in registers at join needs the admission snapshots until then.
/// The children produce the writebacks locally before the next callable.
inline void plan_register_spawn_inputs(const CoroGraph &graph, size_t domain,
                                       CoroFrameIOPlan &plan) noexcept {
    if (graph.spawn_edge_count() == 0u) { return; }
    // When a child replays dispatch_id/size the compiler needs no user
    // capture. The register implementation starts it at the parent's join,
    // so the corresponding logical launch fields have to reach that point.
    constexpr auto identity_count = CoroFrameDesc::reserved_field_count - 1u;
    luisa::vector<uint32_t> required(graph.frame_domain_count(), 0u);
    for (const auto &node : graph.nodes()) {
        for (auto f : node.input_fields) {
            if (f < identity_count) { required[node.domain_id] |= 1u << f; }
        }
    }
    // Nested register jobs inherit the same identity.
    for (bool changed = true; changed;) {
        changed = false;
        for (const auto &site : graph.spawn_edges()) {
            auto &mask = required[site.parent_domain_id];
            const auto old = mask;
            for (const auto &job : site.jobs) { mask |= required[job.child_domain_id]; }
            changed |= old != mask;
        }
    }
    luisa::vector<uint32_t> live(graph.node_count(), 0u);
    for (const auto &site : graph.spawn_edges()) {
        if (site.parent_domain_id != domain) { continue; }
        const auto join = site.after_spawn_node_index;
        auto &inputs = plan.input_fields[join];
        luisa::vector<size_t> captures;
        for (const auto &job : site.jobs) {
            live[join] |= required[job.child_domain_id];
            for (const auto &m : job.shared_read_mappings) {
                coro_frame_append_unique(captures, m.parent_field_index);
            }
            for (const auto &m : job.seed_mappings) {
                coro_frame_append_unique(captures, m.parent_field_index);
            }
        }
        for (const auto &edge : graph.join_edges()) {
            if (edge.parent_domain_id != domain || edge.site_index != site.site_index) { continue; }
            for (const auto &m : edge.writeback_mappings) {
                auto f = m.parent_field_index;
                inputs.erase(std::remove(inputs.begin(), inputs.end(), f), inputs.end());
            }
        }
        for (auto f = 0u; f < identity_count; ++f) {
            if (live[join] & (1u << f)) { coro_frame_append_unique(inputs, f); }
        }
        for (auto f : captures) { coro_frame_append_unique(inputs, f); }
        luisa::sort(inputs.begin(), inputs.end());
        auto retain = [&](size_t i) noexcept {
            auto &fields = plan.relocation_fields[i];
            for (auto f : captures) { coro_frame_append_unique(fields, f); }
            luisa::sort(fields.begin(), fields.end());
        };
        retain(join);
        site.visit_stolen_continuations(graph.nodes(), retain);
    }
    // The launch identity is immutable. Store once at entry and keep it
    // through intermediate relocations, including alternative join paths.
    for (bool changed = true; changed;) {
        changed = false;
        for (const auto &edge : graph.edges()) {
            auto &from = live[edge.from_index];
            const auto old = from;
            from |= live[edge.to_index];
            changed |= old != from;
        }
    }
    const auto entry = graph.frame_domain(domain).entry_node_index;
    auto retain_identity = [&](auto &fields, size_t target) {
        if (!live[target]) { return; }
        for (auto f = 0u; f < identity_count; ++f) {
            if (live[target] & (1u << f)) { coro_frame_append_unique(fields, f); }
        }
        luisa::sort(fields.begin(), fields.end());
    };
    for (const auto &node : graph.nodes()) {
        if (node.domain_id != domain || node.index == entry) { continue; }
        retain_identity(plan.relocation_fields[node.index], node.index);
    }
    for (const auto &edge : graph.edges()) {
        if (edge.from_index == entry) {
            retain_identity(plan.transition_output_fields[entry][edge.to_index], edge.to_index);
        }
    }
}

/// Execute all child domains of one SpawnEdge synchronously in registers,
/// supporting nested $await inside child jobs and writing disjoint JoinEdge
/// writebacks directly back into `parent_frame`.
template<typename CoroT, typename... Args>
inline void run_register_spawn_jobs(
    const CoroT &coro,
    size_t spawn_edge_index,
    CoroFrame &parent_frame,
    const Var<std::remove_cvref_t<Args>> &...args) noexcept {
    const auto &graph = coro.graph();
    auto run_domain = [&](auto &self, size_t dom_id, CoroFrame &frame,
                          uint32_t stop_token) noexcept -> void {
        loop([&] {
            auto has_active_token =
                stop_token == 0u ?
                    !frame.is_terminated() :
                    (!frame.is_terminated() & (frame.target_token != stop_token));
            if_(!has_active_token, [&] { break_(); });
            auto dispatch = switch_(frame.target_token);
            const size_t entry_idx = graph.frame_domain(dom_id).entry_node_index;
            for (size_t ni = 0u; ni < graph.node_count(); ++ni) {
                const auto &n = graph.node(ni);
                if (n.domain_id != dom_id ||
                    n.role != CoroGraph::Node::Role::continuation ||
                    n.index == entry_idx) {
                    continue;
                }
                const CoroGraph::SpawnEdge *matched_se = nullptr;
                for (size_t se_i = 0u; se_i < graph.spawn_edge_count(); ++se_i) {
                    const auto &se = graph.spawn_edge(se_i);
                    if (se.parent_domain_id == dom_id &&
                        se.after_spawn_node_index == n.index) {
                        matched_se = &se;
                        break;
                    }
                }
                dispatch = std::move(dispatch).case_(
                    static_cast<uint>(n.token), [&, ni, matched_se] {
                        if (matched_se != nullptr) {
                            run_register_spawn_jobs<CoroT, Args...>(
                                coro,
                                static_cast<size_t>(matched_se - graph.spawn_edges().data()),
                                frame, args...);
                        }
                        coro[ni](frame, args...);
                    });
            }
            std::move(dispatch).default_([] {});
        });
    };

    const auto &se = graph.spawn_edge(spawn_edge_index);
    for (size_t ji = 0u; ji < se.jobs.size(); ++ji) {
        const auto &jg = se.jobs[ji];
        const auto &cdom = graph.frame_domain(jg.child_domain_id);

        const CoroGraph::JoinEdge *matched_je = nullptr;
        for (const auto &je : graph.join_edges()) {
            if (je.child_domain_id == jg.child_domain_id) {
                matched_je = &je;
                break;
            }
        }
        LUISA_ASSERT(matched_je != nullptr,
                     "Joined SpawnJobGroup is missing its JoinEdge (domain {}).",
                     jg.child_domain_id);

        auto c_frame = CoroFrame::create(&cdom.frame_desc);
        c_frame.coro_id = parent_frame.coro_id;
        c_frame.dispatch_size_x = parent_frame.dispatch_size_x;
        c_frame.dispatch_size_y = parent_frame.dispatch_size_y;
        c_frame.dispatch_size_z = parent_frame.dispatch_size_z;
        c_frame.target_token = static_cast<uint>(jg.child_entry_token);

        for (const auto &m : jg.shared_read_mappings) {
            coro_frame_copy_member(c_frame, m.child_field_index,
                                   parent_frame, m.parent_field_index);
        }
        for (const auto &m : jg.seed_mappings) {
            coro_frame_copy_member(c_frame, m.child_field_index,
                                   parent_frame, m.parent_field_index);
        }

        coro[jg.child_entry_node_index](c_frame, args...);
        const auto stop_tok = static_cast<uint32_t>(matched_je->child_exit_token);
        run_domain(run_domain, jg.child_domain_id, c_frame, stop_tok);
        for (const auto &wb : matched_je->writeback_mappings) {
            coro_frame_copy_member(parent_frame, wb.parent_field_index,
                                   c_frame, wb.child_field_index);
        }
    }
}

}// namespace luisa::compute::coro::detail
