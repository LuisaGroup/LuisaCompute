//
// Non-template planning and SOA layout helpers for FusedCoroScheduler.
//

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

#include <luisa/core/dll_export.h>
#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/coro/coro_frame_storage.h>
#include <luisa/coro/coro_graph.h>
#include <luisa/coro/coro_scheduler.h>
#include <luisa/dsl/coro_frame.h>

namespace luisa::compute::coro {

struct FusedCoroSchedulerConfig;

namespace detail {

inline constexpr uint32_t kFusedInvalidQueue = std::numeric_limits<uint32_t>::max();

struct FusedResolvedField {
    size_t domain_id{0u};
    size_t field_index{0u};
    luisa::vector<size_t> hop_domains;
};

struct FusedQueueInfo {
    enum class Kind : uint8_t {
        free_pool,
        resume,
        spawner,
        extension,
    };
    Kind kind{Kind::resume};
    uint32_t domain_id{0u};
    uint32_t depth{0u};
    uint32_t capacity{0u};
    uint32_t ring_base{0u};
    uint32_t ring_cap{0u};
    uint32_t tail_index{0u};
    size_t owner_index{0u};
};

struct FusedDomainPlan {
    uint32_t capacity{0u};
    uint32_t depth{0u};
    size_t parent_domain_id{0u};
    size_t entry_node_index{0u};
    luisa::optional<size_t> parent_slot_field;
    size_t owner_spawn_edge_idx{static_cast<size_t>(-1)};
    size_t owner_job_idx{static_cast<size_t>(-1)};
    size_t owner_join_edge_idx{static_cast<size_t>(-1)};
    CoroFrameDesc frame_desc;
    std::array<bool, CoroFrameDesc::reserved_field_count> needed_reserved{};
    luisa::vector<uint8_t> omitted_field_flags;
    luisa::vector<size_t> preserved_fields;
    CoroFrameStorageLayout layout;
    CoroFrameIOPlan io_plan;
    uint32_t free_queue_id{kFusedInvalidQueue};
    uint32_t resume_queue_id{kFusedInvalidQueue};
    luisa::vector<size_t> ancestor_chain;
};

struct FusedSpawnSitePlan {
    size_t site_index{0u};
    size_t spawn_edge_index{0u};
    uint32_t parent_domain_id{0u};
    uint32_t depth{0u};
    size_t from_node_index{0u};
    size_t after_spawn_node_index{0u};
    luisa::optional<size_t> stolen_entry_node_index;
    uint32_t spawn_token{0u};
    uint32_t join_token{0u};
    bool is_joined{true};
    bool has_stolen_job{false};
    bool needs_join_counter{false};
    uint32_t spawner_queue_id{kFusedInvalidQueue};
    uint32_t join_counter_offset{0u};
    uint32_t initial_join_count{0u};
    uint32_t child_heads_offset{0u};
    luisa::vector<uint32_t> child_domains;
    luisa::vector<size_t> sibling_wb_parent_fields;
    luisa::vector<size_t> join_edge_indices;
};

struct FusedExtStagePlan {
    size_t boundary_index{0u};
    size_t stage_index_in_boundary{0u};
    uint32_t domain_id{0u};
    uint32_t depth{0u};
    uint32_t queue_id{kFusedInvalidQueue};
};

struct FusedCoroPlan {
    bool has_spawn{false};
    bool has_extensions{false};
    uint32_t total_join_counter_slots{0u};
    uint32_t total_spawn_jobs{0u};
    uint32_t max_depth{0u};
    uint32_t max_domain_capacity{0u};
    uint32_t ring_size{0u};
    uint32_t d0_free_head_tail_index{kFusedInvalidQueue};
    uint32_t total_tail_slots{0u};

    // Snapshot of copyable CoroGraph topology so FusedCoroScheduler never
    // retains a dangling pointer to the caller's Coroutine object.
    luisa::vector<CoroGraph::Node> nodes;
    luisa::vector<CoroGraph::FrameDomain> frame_domains;
    luisa::vector<CoroGraph::SpawnEdge> spawn_edges;
    luisa::vector<CoroGraph::JoinEdge> join_edges;

    luisa::vector<FusedDomainPlan> domains;
    luisa::vector<FusedQueueInfo> queues;
    luisa::vector<FusedSpawnSitePlan> spawn_sites;
    luisa::vector<size_t> boundary_domains;
    luisa::vector<FusedExtStagePlan> ext_stages;
};

[[nodiscard]] LUISA_CORO_API FusedCoroPlan build_fused_coro_plan(
    const CoroGraph &graph,
    const CoroFrameDesc &root_frame,
    const FusedCoroSchedulerConfig &config,
    bool disable_packed_soa) noexcept;

[[nodiscard]] LUISA_CORO_API bool fused_plan_is_field_omitted(
    const FusedCoroPlan &plan,
    size_t dom_id,
    size_t field_index,
    bool soa) noexcept;

[[nodiscard]] LUISA_CORO_API FusedResolvedField fused_plan_resolve_field(
    const FusedCoroPlan &plan,
    size_t dom_id,
    size_t field_index,
    bool soa) noexcept;

[[nodiscard]] LUISA_CORO_API luisa::vector<size_t> fused_plan_filter_store_fields(
    const FusedCoroPlan &plan,
    size_t dom_id,
    bool soa,
    luisa::span<const size_t> fields,
    luisa::span<const size_t> exclude = {}) noexcept;

struct FusedActiveDomains {
    luisa::vector<uint8_t> domain_active;
    luisa::vector<uint8_t> site_needs_cut;
};

struct FusedCoroBufferSpec {
    bool uses_cut_runtime{false};
    luisa::vector<size_t> frame_buffer_bytes;
    size_t ring_slots_count{0u};
    size_t tails_count{0u};
    size_t join_counters_count{0u};
    size_t ext_scratch_indices_count{0u};
    size_t admit_child_heads_count{0u};
    size_t advance_ready_flags_count{0u};
    CoroSchedulerDeviceMemoryUsage usage{};
};

[[nodiscard]] LUISA_CORO_API FusedActiveDomains fused_plan_active_domains(
    const FusedCoroPlan &plan,
    luisa::span<const uint8_t> domain_has_cut) noexcept;

[[nodiscard]] LUISA_CORO_API FusedCoroBufferSpec build_fused_coro_buffer_spec(
    const FusedCoroPlan &plan,
    luisa::span<const uint8_t> domain_active,
    bool uses_cut_runtime,
    bool any_filtered_advance,
    luisa::span<const CoroAsyncTransientStageInfo> async_stages = {},
    luisa::span<const uint> async_domain_caps = {},
    uint global_async_max_slots = 0u) noexcept;

[[nodiscard]] LUISA_CORO_API luisa::vector<size_t> fused_plan_live_fields_for_node(
    const FusedCoroPlan &plan,
    size_t dom_id,
    size_t node_index,
    bool soa,
    luisa::span<const size_t> extra_fields = {},
    luisa::span<const size_t> exclude = {}) noexcept;

}// namespace detail
}// namespace luisa::compute::coro
