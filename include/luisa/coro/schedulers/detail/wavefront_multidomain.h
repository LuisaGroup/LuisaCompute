//
// Non-template multi-domain planning and queue layout helpers for
// WavefrontCoroScheduler's native $await / $async integration.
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

struct WavefrontCoroSchedulerConfig;

namespace detail {

inline constexpr uint32_t kWavefrontInvalidQueue = std::numeric_limits<uint32_t>::max();

struct WavefrontResolvedField {
    size_t domain_id{0u};
    size_t field_index{0u};
    luisa::vector<size_t> hop_domains;
};

struct WavefrontSideQueueInfo {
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

struct WavefrontSideNodeInfo {
    uint32_t domain_id{0u};
    uint32_t side_queue_id{kWavefrontInvalidQueue};
    uint32_t block_size{256u};
    bool is_runnable{false};
};

struct WavefrontDomainPlan {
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
    CoroFrameStorageLayout layout;
    CoroFrameIOPlan io_plan;
    uint32_t free_queue_id{kWavefrontInvalidQueue};
    luisa::vector<size_t> ancestor_chain;
};

struct WavefrontSpawnSitePlan {
    size_t site_index{0u};
    size_t spawn_edge_index{0u};
    uint32_t parent_domain_id{0u};
    uint32_t depth{0u};
    size_t from_node_index{0u};
    size_t after_spawn_node_index{0u};
    luisa::optional<size_t> stolen_entry_node_index;
    luisa::optional<size_t> join_wait_node_index;
    uint32_t spawn_token{0u};
    uint32_t join_token{0u};
    bool has_stolen_job{false};
    // For parent_domain_id == 0: token IDs inside domain 0's queue table.
    uint32_t d0_admit_token{kWavefrontInvalidQueue};
    uint32_t d0_join_arrive_token{kWavefrontInvalidQueue};
    uint32_t d0_join_wait_token{kWavefrontInvalidQueue};
    // For parent_domain_id >= 1: ring queue index in side_queues.
    uint32_t side_spawner_queue_id{kWavefrontInvalidQueue};
    uint32_t join_counter_offset{0u};
    uint32_t initial_join_count{0u};
    uint32_t child_heads_offset{0u};
    luisa::vector<uint32_t> child_domains;
    luisa::vector<size_t> sibling_wb_parent_fields;
    luisa::vector<size_t> join_edge_indices;
};

struct WavefrontMultiDomainPlan {
    bool has_spawn{false};
    uint32_t domain0_node_count{0u};
    uint32_t domain0_spawn_queue_base{0u};
    uint32_t domain0_spawn_queue_count{0u};
    uint32_t total_join_counter_slots{0u};
    uint32_t max_depth{0u};
    uint32_t max_side_capacity{0u};
    uint32_t max_jobs_per_site{0u};
    uint32_t total_spawn_jobs{0u};
    uint32_t side_ring_size{0u};

    luisa::vector<WavefrontDomainPlan> domains;
    luisa::vector<WavefrontSideQueueInfo> side_queues;
    luisa::vector<WavefrontSideNodeInfo> nodes;
    luisa::vector<WavefrontSpawnSitePlan> spawn_sites;

    // Indexed by (queue_token - domain0_spawn_queue_base) for domain-0 spawn queues.
    luisa::vector<uint8_t> d0_spawn_queue_is_passive;
    luisa::vector<uint32_t> d0_spawn_queue_admit_site;
    luisa::vector<uint32_t> d0_spawn_queue_join_arrive_site;
    luisa::vector<luisa::vector<size_t>> d0_spawn_queue_relocation_fields;

    // Extra fields that domain 0 must keep as standalone SOA columns and
    // preserve across entry/relocation for live children.
    luisa::vector<size_t> d0_extra_standalone_fields;
    luisa::vector<size_t> d0_stolen_preserve_fields;
    std::array<bool, CoroFrameDesc::reserved_field_count> d0_needed_reserved{};

    // Direct joined child domains of domain 0 (parent_domain_id == 0 && parent_slot_field).
    luisa::vector<uint32_t> d0_direct_joined_children;

    // Boundary index -> owning domain_id; side-domain extension stage queue IDs.
    luisa::vector<size_t> boundary_domains;
    // Per side-domain boundary stage: (boundary_idx, stage_idx_in_boundary, domain_id, queue_id).
    struct SideExtStagePlan {
        size_t boundary_index{0u};
        size_t stage_index_in_boundary{0u};
        uint32_t domain_id{0u};
        uint32_t depth{0u};
        uint32_t queue_id{kWavefrontInvalidQueue};
    };
    luisa::vector<SideExtStagePlan> side_ext_stages;
};

[[nodiscard]] LUISA_CORO_API WavefrontMultiDomainPlan
build_wavefront_multidomain_plan(
    const CoroGraph &graph,
    const CoroFrameDesc &root_frame,
    const WavefrontCoroSchedulerConfig &config,
    bool disable_packed_soa,
    size_t d0_ext_stage_count) noexcept;

[[nodiscard]] LUISA_CORO_API bool wavefront_multidomain_is_field_omitted(
    const WavefrontMultiDomainPlan &plan,
    size_t dom_id,
    size_t field_index,
    bool soa) noexcept;

[[nodiscard]] LUISA_CORO_API WavefrontResolvedField
wavefront_multidomain_resolve_field(
    const WavefrontMultiDomainPlan &plan,
    const CoroGraph &graph,
    size_t dom_id,
    size_t field_index,
    bool soa) noexcept;

// Root and child extensions use the same ready flags. A child pool can be
// wider than the root, but a root-only filter never addresses the child pool.
struct WavefrontAdvanceFilters {
    bool root{false};
    bool side{false};

    [[nodiscard]] constexpr size_t ready_count(size_t root_capacity,
                                               size_t side_capacity) const noexcept {
        if (side && side_capacity > root_capacity) { return side_capacity; }
        return root || side ? root_capacity : 0u;
    }
};

struct WavefrontCoroBufferSpec {
    size_t frame_buffer_bytes{0u};
    luisa::vector<size_t> side_frame_buffer_bytes;
    size_t side_ring_slots_count{0u};
    size_t side_tails_count{0u};
    size_t spawn_join_counters_count{0u};
    size_t d0_slot_reloc_count{0u};
    size_t side_ext_scratch_indices_count{0u};
    size_t side_admit_child_heads_count{0u};
    size_t side_ext_route_buffer_count{0u};
    size_t resume_index_count{0u};
    size_t identity_index_count{0u};
    size_t resume_count_count{0u};
    size_t resume_offset_count{0u};
    size_t global_buffer_count{0u};
    size_t extension_route_buffer_count{0u};
    size_t async_slot_source_queue_count{0u};
    size_t sort_index_count{0u};
    size_t sort_key_count{0u};
    uint sort_temp_max_digit{0u};
    size_t compact_reloc_count{0u};
    size_t advance_ready_flags_count{0u};
    CoroSchedulerDeviceMemoryUsage usage{};
};

struct WavefrontCoroBufferSpecInput {
    const WavefrontMultiDomainPlan &md_plan;
    size_t d0_frame_bytes{0u};
    uint thread_count{0u};
    bool incremental_continuation_counts{false};
    uint total_token_count{0u};
    size_t boundary_count{0u};
    bool has_d0_ext{false};
    bool has_side_ext{false};
    uint async_slot_count{0u};
    bool use_sort{false};
    uint sort_max_digit{0u};
    size_t compact_reloc_count{0u};
    WavefrontAdvanceFilters advance_filters{};
    luisa::span<const CoroAsyncTransientStageInfo> side_async_stages{};
    luisa::span<const uint> side_async_domain_caps{};
    uint global_async_max_slots{0u};
};

[[nodiscard]] LUISA_CORO_API WavefrontCoroBufferSpec
build_wavefront_coro_buffer_spec(
    const WavefrontCoroBufferSpecInput &input) noexcept;

[[nodiscard]] LUISA_CORO_API CoroSchedulerDeviceMemoryUsage
quote_wavefront_coro_device_memory(
    luisa::string_view backend_name,
    uint device_warp_size,
    const CoroGraph &graph,
    const CoroFrameDesc &root_frame,
    const WavefrontCoroSchedulerConfig &config,
    bool assume_filtered_advance = false,
    bool assume_side_blocking_async = false,
    const CoroExtensionMemoryBindings *bindings = nullptr) noexcept;

[[nodiscard]] LUISA_CORO_API luisa::vector<size_t>
wavefront_multidomain_filter_store_fields(
    const WavefrontMultiDomainPlan &plan,
    size_t dom_id,
    bool soa,
    luisa::span<const size_t> fields,
    luisa::span<const size_t> exclude = {}) noexcept;

}// namespace detail
}// namespace luisa::compute::coro
