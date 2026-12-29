//
// Synchronous in-register $spawn / $job execution helper for register-resident
// coroutine schedulers (StateMachine, PersistentThreads, Fused).
//

#pragma once

#include <type_traits>

#include <luisa/core/logging.h>
#include <luisa/coro/coro_frame_storage.h>
#include <luisa/coro/coro_graph.h>
#include <luisa/dsl/coro_frame.h>
#include <luisa/dsl/sugar.h>

namespace luisa::compute::coro::detail {

/// Execute all child domains of one SpawnEdge synchronously in registers,
/// supporting nested $spawn inside child jobs and writing disjoint JoinEdge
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
        if (jg.is_joined) {
            for (const auto &je : graph.join_edges()) {
                if (je.child_domain_id == jg.child_domain_id) {
                    matched_je = &je;
                    break;
                }
            }
            LUISA_ASSERT(matched_je != nullptr,
                         "Joined SpawnJobGroup is missing its JoinEdge (domain {}).",
                         jg.child_domain_id);
        }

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
        const uint32_t stop_tok = jg.is_joined ?
                                      static_cast<uint32_t>(matched_je->child_exit_token) :
                                      0u;
        run_domain(run_domain, jg.child_domain_id, c_frame, stop_tok);
        if (jg.is_joined) {
            for (const auto &wb : matched_je->writeback_mappings) {
                coro_frame_copy_member(parent_frame, wb.parent_field_index,
                                       c_frame, wb.child_field_index);
            }
        }
    }
}

}// namespace luisa::compute::coro::detail
