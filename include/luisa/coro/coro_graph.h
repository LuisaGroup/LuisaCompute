#pragma once

#include <luisa/core/dll_export.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/ast/coro_suspend.h>
#include <luisa/ast/coro_call.h>
#include <luisa/coro/coro_slot_access.h>
#include <luisa/dsl/coro_frame.h>

namespace luisa::compute::xir {
class Module;
struct CoroMaterializeInfo;
struct CoroCfgDistillResult;
struct CoroSplitInfo;
}// namespace luisa::compute::xir

namespace luisa::compute::detail {
struct CoroCompileCacheCodec;
}// namespace luisa::compute::detail

namespace luisa::compute::coro {

enum class CoroStageExecutionHint : uint8_t {
    synchronous = 0u,
    blocking_async = 1u,
};

inline constexpr luisa::string_view kCoroScheduleBlockingAsyncAttr =
    "luisa.coro.schedule.blocking_async";
inline constexpr luisa::string_view kCoroScheduleAsyncDomainAttr =
    "luisa.coro.schedule.async_domain";

/// Token-based transition graph between continuation scopes.
/// Built from coro CFG analysis, split feedback, and materialization feedback.
class LUISA_CORO_API CoroGraph {
    friend struct luisa::compute::detail::CoroCompileCacheCodec;

public:
    /// Optional scheduling preferences can tolerate a cut eliminated by
    /// optimization. An unknown name or a cut in another domain is distinct.
    enum class SuspendStatus : uint8_t { unknown, live, eliminated };

    struct EliminatedSuspend {
        size_t domain_id{0u};
        luisa::string name;
    };

    /// A node in the coroutine graph — one per continuation scope.
    // The lowering module is temporary. Nodes retain only stable
    // identifiers. Coroutine::operator[](node.index) owns the executable
    // continuation both on a fresh compile and on a cache hit.
    struct Node {
        enum class Role : uint8_t {
            continuation = 0u,
            child_prologue = 1u,
            child_join_exit = 2u,
        };

        size_t index{0u};                              // scope index (0 = entry)
        luisa::string name;                            // suspend name (empty for entry)
        size_t token{0u};                              // suspend token value (0 for entry)
        size_t domain_id{0u};                          // owning FrameDomain index (0 = root)
        size_t depth{0u};                              // static $await nesting depth (0 = root)
        Role role{Role::continuation};                 // execution role in multi-domain scheduler
        bool is_terminal{false};                       // terminal scope (no outgoing transitions)
        luisa::vector<size_t> input_fields;
        luisa::vector<size_t> output_fields;
        // Physical frame fields in live_begin(scope). Unlike input_fields,
        // this includes dormant state that passes through this continuation
        // and is first consumed by a later one. A compacting scheduler must
        // preserve this complete token-indexed payload while relocating a
        // queued frame.
        luisa::vector<size_t> relocation_fields;
        luisa::vector<size_t> targets;

        [[nodiscard]] auto input_field_span() const noexcept { return luisa::span{input_fields}; }
        [[nodiscard]] auto output_field_span() const noexcept { return luisa::span{output_fields}; }
        [[nodiscard]] auto relocation_field_span() const noexcept { return luisa::span{relocation_fields}; }
        [[nodiscard]] auto target_span() const noexcept { return luisa::span{targets}; }
    };

    /// One frame storage domain (0 = root coroutine, 1..G = child $async).
    struct FrameDomain {
        size_t domain_id{0u};
        size_t depth{0u};
        size_t entry_node_index{0u};
        luisa::string name;
        CoroFrameDesc frame_desc;
        // Every child domain references its parent slot until it arrives at the join.
        luisa::optional<size_t> parent_slot_field;
    };

    /// Mapping between a parent FrameDomain field and a child FrameDomain field.
    struct SpawnFieldMapping {
        size_t parent_field_index{0u};
        size_t child_field_index{0u};
        luisa::string name;
        const Type *type{nullptr};
        const Type *carrier_type{nullptr};
        bool widened_bool{false};
        // Optional relative projection within parent/child aggregate when partitioned.
        luisa::vector<uint32_t> access_chain;
        luisa::optional<uint32_t> bit_offset;
    };

    /// One static child job group launched by a $await statement.
    struct SpawnJobGroup {
        size_t job_index{0u};
        size_t child_domain_id{0u};
        size_t child_entry_node_index{0u};
        size_t child_entry_token{0u};
        luisa::string name;
        // Joined read-only inputs (wavefront omits from child SOA and reads parent via parent_slot).
        luisa::vector<SpawnFieldMapping> shared_read_mappings;
        // Seed read-modify-write inputs before starting the child.
        luisa::vector<SpawnFieldMapping> seed_mappings;
    };

    /// Cross-domain 1-to-many fork edge produced by lowering a $await statement.
    struct SpawnEdge {
        size_t site_index{0u};
        size_t from_node_index{0u};
        size_t after_spawn_node_index{0u};
        luisa::optional<size_t> stolen_entry_node_index;
        luisa::optional<size_t> join_wait_node_index;
        size_t parent_domain_id{0u};
        size_t depth{0u};
        size_t spawn_token{0u};
        size_t after_spawn_token{0u};
        luisa::optional<size_t> stolen_entry_token;
        luisa::optional<size_t> join_token;
        bool has_stolen_job{false};
        luisa::vector<SpawnJobGroup> jobs;

        /// Visit only parent continuations between admission and join.
        /// The group may contain loops and nested groups. Its own join
        /// ends the lifetime even if a loop immediately re-enters it.
        template<typename F>
        void visit_stolen_continuations(luisa::span<const Node> nodes, F &&visit) const noexcept {
            if (!stolen_entry_node_index) { return; }
            luisa::vector<uint8_t> visited(nodes.size(), 0u);
            luisa::vector<size_t> pending{*stolen_entry_node_index};
            while (!pending.empty()) {
                auto i = pending.back();
                pending.pop_back();
                if (i >= nodes.size() || i == after_spawn_node_index || visited[i]) { continue; }
                visited[i] = 1u;
                visit(i);
                for (auto next : nodes[i].targets) { pending.emplace_back(next); }
            }
        }
    };

    /// Cross-domain many-to-1 join edge carrying disjoint writebacks back to parent.
    struct JoinEdge {
        size_t site_index{0u};
        size_t job_index{0u};
        size_t child_domain_id{0u};
        size_t child_exit_node_index{0u};
        size_t child_exit_token{0u};
        size_t parent_domain_id{0u};
        size_t after_spawn_node_index{0u};
        size_t after_spawn_token{0u};
        luisa::vector<SpawnFieldMapping> writeback_mappings;
    };

    /// A directed edge between two continuation scopes.
    struct Edge {
        size_t from_index{0u};             // source node index
        size_t to_index{0u};               // target node index
        luisa::vector<size_t> load_fields; // frame fields loaded at resume
        luisa::vector<size_t> store_fields;// frame fields stored at suspend
    };

    /// One logical data-flow set and its deduplicated projection through frame
    /// coloring. `slots` are physical CoroFrameDesc field indices, including
    /// the reserved-field offset convention used by frame storage helpers.
    struct SlotSet {
        luisa::vector<size_t> frame_values;
        luisa::vector<size_t> slots;

        [[nodiscard]] auto frame_value_span() const noexcept {
            return luisa::span{frame_values};
        }
        [[nodiscard]] auto slot_span() const noexcept {
            return luisa::span{slots};
        }
    };

    /// Partial-frame reconstruction contract for one Extension. Logical
    /// liveness is computed before coloring; every SlotSet is its physical
    /// projection. `reconstruct_slots` is use.slots union RMW carriers.
    struct Stage {
        size_t extension_index{0u};
        SlotSet use;
        SlotSet def;
        SlotSet live_in;
        SlotSet live_out;
        SlotSet preserve;
        SlotSet required_def;
        luisa::vector<size_t> rmw_slots;
        luisa::vector<size_t> reconstruct_slots;
        CoroStageExecutionHint execution_hint{CoroStageExecutionHint::synchronous};
        luisa::string async_domain;

        [[nodiscard]] bool is_blocking_async() const noexcept {
            return execution_hint == CoroStageExecutionHint::blocking_async;
        }
        [[nodiscard]] auto rmw_slot_span() const noexcept {
            return luisa::span{rmw_slots};
        }
        [[nodiscard]] auto reconstruct_slot_span() const noexcept {
            return luisa::span{reconstruct_slots};
        }
        [[nodiscard]] auto dirty_slot_span() const noexcept {
            return def.slot_span();
        }
        [[nodiscard]] auto required_writeback_slot_span() const noexcept {
            return required_def.slot_span();
        }
    };

    /// One static suspend instruction. Unlike Edge, boundaries are never
    /// coalesced merely because they have the same source and destination;
    /// complete extension objects and their typed slot projections remain
    /// one-to-one with the source suspension site.
    struct Boundary {
        struct Export {
            luisa::string name;
            CoroSlotAccess value;
        };
        luisa::vector<Export> exports;
        size_t index{0u};
        size_t from_index{0u};
        size_t to_index{0u};
        size_t token{0u};
        luisa::vector<CoroSuspendExtensionPtr> extensions;
        // Owner binding index -> typed projection into existing frame slots.
        luisa::vector<CoroSlotAccess> bindings;
        // Exact source spill and target-resident certificates for this static
        // edge, followed by one partial-frame plan per Extension.
        SlotSet source_store;
        SlotSet target_live;
        luisa::vector<Stage> stages;

        [[nodiscard]] auto extension_span() const noexcept {
            return luisa::span{extensions};
        }
        [[nodiscard]] auto binding_span() const noexcept {
            return luisa::span{bindings};
        }
        [[nodiscard]] auto stage_span() const noexcept {
            return luisa::span{stages};
        }
    };

private:
    CoroCallGraph _call_graph;
    luisa::vector<FrameDomain> _frame_domains;
    luisa::vector<EliminatedSuspend> _eliminated_suspends;
    luisa::vector<Node> _nodes;
    luisa::vector<Edge> _edges;
    luisa::vector<Boundary> _boundaries;
    luisa::vector<SpawnEdge> _spawn_edges;
    luisa::vector<JoinEdge> _join_edges;
    luisa::unordered_map<size_t, size_t> _token_to_index;
    luisa::unordered_map<luisa::string, size_t> _name_to_index;

public:
    CoroGraph() noexcept = default;
    ~CoroGraph() noexcept = default;

    // Disallow copy; allow move
    CoroGraph(const CoroGraph &) = delete;
    CoroGraph &operator=(const CoroGraph &) = delete;
    CoroGraph(CoroGraph &&) noexcept = default;
    CoroGraph &operator=(CoroGraph &&) noexcept = default;

    // Call/return edges are internal execution transfers, not queue yields.
    // They retain static function identity even though scheduler nodes are
    // still indexed only by actual suspend/resume tokens.
    [[nodiscard]] const CoroCallGraph &call_graph() const noexcept { return _call_graph; }
    void set_call_graph(CoroCallGraph graph) noexcept { _call_graph = std::move(graph); }

    // --- Accessors ---

    [[nodiscard]] size_t node_count() const noexcept;
    [[nodiscard]] const Node &node(size_t index) const noexcept;
    [[nodiscard]] size_t entry_index() const noexcept { return 0u; }

    /// Lookup by suspend token. Returns nullptr if not found.
    [[nodiscard]] const Node *node_by_token(size_t token) const noexcept;

    /// Lookup by suspend name. Returns primary domain (lowest domain_id) match or nullptr.
    [[nodiscard]] const Node *node_by_name(luisa::string_view name) const noexcept;

    /// Lookup by suspend name within a specific FrameDomain. Returns nullptr if not found.
    [[nodiscard]] const Node *node_by_name(luisa::string_view name, size_t domain_id) const noexcept;

    /// A live cut wins over any eliminated namesakes in the same domain.
    [[nodiscard]] SuspendStatus suspend_status(luisa::string_view name, size_t domain_id) const noexcept;
    [[nodiscard]] auto eliminated_suspends() const noexcept {
        return luisa::span{_eliminated_suspends};
    }

    /// Return all nodes matching a suspend name across all FrameDomains.
    [[nodiscard]] luisa::vector<const Node *> nodes_by_name(luisa::string_view name) const noexcept;

    [[nodiscard]] size_t edge_count() const noexcept;
    [[nodiscard]] const Edge *edge(size_t from, size_t to) const noexcept;
    [[nodiscard]] size_t boundary_count() const noexcept {
        return _boundaries.size();
    }
    /// A queue observes a field only when every incoming suspension
    /// exports the same name, logical type and physical projection.
    [[nodiscard]] luisa::optional<size_t> exported_field(
        size_t node_index, luisa::string_view name, const Type *type) const noexcept;
    [[nodiscard]] const Boundary &boundary(size_t index) const noexcept {
        return _boundaries[index];
    }
    [[nodiscard]] size_t frame_domain_count() const noexcept {
        return _frame_domains.size();
    }
    [[nodiscard]] const FrameDomain &frame_domain(size_t index) const noexcept {
        return _frame_domains[index];
    }
    [[nodiscard]] auto frame_domains() const noexcept {
        return luisa::span{_frame_domains};
    }
    /// Lookup a FrameDomain by its domain name (or unique SpawnJobGroup name).
    /// Returns nullptr if empty or not found.
    [[nodiscard]] const FrameDomain *domain_by_name(luisa::string_view name) const noexcept;
    [[nodiscard]] size_t spawn_edge_count() const noexcept {
        return _spawn_edges.size();
    }
    [[nodiscard]] const SpawnEdge &spawn_edge(size_t index) const noexcept {
        return _spawn_edges[index];
    }
    [[nodiscard]] auto spawn_edges() const noexcept {
        return luisa::span{_spawn_edges};
    }
    [[nodiscard]] size_t join_edge_count() const noexcept {
        return _join_edges.size();
    }
    [[nodiscard]] const JoinEdge &join_edge(size_t index) const noexcept {
        return _join_edges[index];
    }
    [[nodiscard]] auto join_edges() const noexcept {
        return luisa::span{_join_edges};
    }
    [[nodiscard]] luisa::string dump() const noexcept;

    // --- Iterators ---

    [[nodiscard]] auto nodes() const noexcept { return luisa::span{_nodes}; }
    [[nodiscard]] auto edges() const noexcept { return luisa::span{_edges}; }
    [[nodiscard]] auto boundaries() const noexcept {
        return luisa::span{_boundaries};
    }

    // --- Construction ---

    /// Build a CoroGraph from a post-materialize module and analysis results.
    ///
    /// @param m         Module after coro-split and coro-materialize.
    /// @param info      CoroMaterializeInfo with TransitionEdge data and name_to_field map.
    /// @param cfg       CoroCfgDistillResult with scope/token/name/terminal info.
    [[nodiscard]] static CoroGraph from_module(
        xir::Module &m, const xir::CoroMaterializeInfo &info,
        const xir::CoroCfgDistillResult &cfg) noexcept;
    [[nodiscard]] static CoroGraph from_module(
        xir::Module &m, const xir::CoroMaterializeInfo &info,
        const xir::CoroCfgDistillResult &cfg,
        const xir::CoroSplitInfo &split,
        luisa::vector<EliminatedSuspend> eliminated = {}) noexcept;

    /// Construct a validated multi-domain CoroGraph from assembled domain
    /// descriptors, continuation nodes, edges, boundaries, and spawn/join edges.
    [[nodiscard]] static CoroGraph assemble_multi_domain(
        CoroCallGraph call_graph,
        luisa::vector<FrameDomain> frame_domains,
        luisa::vector<Node> nodes,
        luisa::vector<Edge> edges,
        luisa::vector<Boundary> boundaries,
        luisa::vector<SpawnEdge> spawn_edges,
        luisa::vector<JoinEdge> join_edges,
        luisa::vector<EliminatedSuspend> eliminated = {}) noexcept;
};

}// namespace luisa::compute::coro
