#pragma once

#include <cstddef>
#include <cstdint>

#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/coro/coro_graph.h>
#include <luisa/xir/passes/coro_call.h>
#include <luisa/xir/passes/coro_split.h>
#include <luisa/xir/passes/pass_verification.h>

namespace luisa::compute::xir {
class AllocaInst;
class Argument;
class Function;
class FunctionDefinition;
class Module;
struct CoroCfgDistillResult;
struct CoroMaterializeInfo;
}// namespace luisa::compute::xir

namespace luisa::compute::detail {

class SpawnTokenAllocator {

private:
    luisa::unordered_set<uint32_t> _used;
    uint32_t _next{1u};

public:
    void reserve_existing_tokens(const xir::Module *module) noexcept;
    void reserve_existing_tokens(const xir::Function *function) noexcept;
    void reserve(uint32_t token) noexcept;
    [[nodiscard]] bool is_reserved(uint32_t token) const noexcept;
    [[nodiscard]] uint32_t allocate() noexcept;
};

struct TopRootArgumentSpec {
    const Type *type{nullptr};
    bool is_reference{false};
    luisa::string name;
};

struct LoweredFieldBinding {
    xir::AllocaInst *parent_alloca{nullptr};
    xir::AllocaInst *child_alloca{nullptr};
    size_t parent_field_index{static_cast<size_t>(-1)};
    size_t child_field_index{static_cast<size_t>(-1)};
    luisa::string logical_name;
    const Type *logical_type{nullptr};
    const Type *carrier_type{nullptr};
    bool widened_bool{false};
    luisa::vector<uint32_t> access_chain;
};

struct LoweredJobPlan {
    size_t job_index{0u};
    size_t child_domain_id{0u};
    luisa::string job_name;
    luisa::string domain_name;
    bool is_joined{true};
    luisa::string child_entry_suspend_name;
    luisa::string child_join_suspend_name;
    uint32_t child_entry_token{0u};
    uint32_t child_exit_token{0u};
    xir::AllocaInst *parent_slot_alloca{nullptr};
    luisa::optional<size_t> parent_slot_field;
    size_t child_entry_to_node_index{static_cast<size_t>(-1)};
    size_t child_exit_to_node_index{static_cast<size_t>(-1)};
    luisa::vector<LoweredFieldBinding> shared_read_bindings;
    luisa::vector<LoweredFieldBinding> seed_bindings;
    luisa::vector<LoweredFieldBinding> writeback_bindings;
    luisa::unique_ptr<xir::Module> child_module;
    xir::Function *child_root{nullptr};
};

struct LoweredSpawnSite {
    size_t site_index{0u};
    luisa::string spawn_name;
    luisa::string admit_suspend_name;
    luisa::string join_suspend_name;
    uint32_t spawn_token{0u};
    uint32_t join_token{0u};
    bool is_joined{true};
    bool has_stolen_job{false};
    xir::AllocaInst *join_counter_alloca{nullptr};
    luisa::optional<size_t> join_counter_field;
    size_t admit_from_node_index{static_cast<size_t>(-1)};
    size_t admit_to_node_index{static_cast<size_t>(-1)};
    size_t join_from_node_index{static_cast<size_t>(-1)};
    size_t join_to_node_index{static_cast<size_t>(-1)};
    luisa::vector<LoweredJobPlan> jobs;
};

struct DomainSpawnLoweringResult {
    luisa::vector<LoweredSpawnSite> sites;
    size_t nested_pass_boundary_verifier_count{0u};
    size_t extra_coro_call_count{0u};
};

struct CompiledCoroDomainData {
    size_t domain_id{0u};
    size_t depth{0u};
    size_t parent_domain_id{0u};
    luisa::unique_ptr<xir::Module> module;
    xir::Function *root_function{nullptr};
    xir::CoroCallInfo call_info;
    coro::CoroGraph graph;
    CoroFrameDesc frame_desc;
    xir::CoroSplitInfo split_info;
    luisa::vector<const xir::FunctionDefinition *> continuation_definitions;
    luisa::vector<uint32_t> trigger_tokens;
    luisa::vector<luisa::vector<size_t>> subroutine_source_argument_indices;
    DomainSpawnLoweringResult spawn_lowering;
};

// Lower all live $spawn sites inside `coro_func` for one FrameDomain, carving out
// each non-stolen $job/$jobs body into its own independent child `xir::Module`
// and replacing parent call sites with explicit `spawn.admit` / `spawn.join`
// suspending boundaries.
[[nodiscard]] DomainSpawnLoweringResult coro_spawn_lower_domain_sites(
    xir::Module *module,
    xir::Function *coro_func,
    luisa::span<const TopRootArgumentSpec> top_root_arguments,
    SpawnTokenAllocator &token_allocator,
    const xir::XIRPassVerificationTransaction *verification_transaction,
    bool verify_intermediate_xir,
    size_t &next_site_global_id) noexcept;

// Ensure no child-domain suspend token collides with already-compiled domains
// (e.g. from `coro_call` allocating tokens locally within `coro_func`).
void coro_spawn_ensure_unique_domain_tokens(
    xir::Function *coro_func,
    SpawnTokenAllocator &token_allocator,
    luisa::unordered_set<uint32_t> &reserved_elsewhere) noexcept;

// Keep `shared_read` loads strictly local to each continuation basic block so
// Wavefront can lazily load omitted columns from the parent SOA domain without
// spilling stale SSA copies across unrelated suspend boundaries.
void coro_spawn_rematerialize_cross_block_shared_reads(
    xir::Function *coro_func) noexcept;

struct MergedSpawnDomainsResult {
    coro::CoroGraph graph;
    luisa::vector<const xir::FunctionDefinition *> continuation_definitions;
    luisa::vector<uint32_t> trigger_tokens;
    luisa::vector<luisa::vector<size_t>> subroutine_source_argument_indices;
};

// Resolve dedicated bridge AllocaInst pointers and spawn/join transition edges
// directly from the distilled CoroCfgDistillResult before coro_split detaches
// the source coroutine.
void coro_spawn_resolve_domain_slots(
    DomainSpawnLoweringResult &parent_sites,
    LoweredJobPlan *owner_job_plan,
    const xir::CoroCfgDistillResult &cfg) noexcept;

// Stitch per-domain `CoroGraph`s into a single unified multi-domain `CoroGraph`
// with populated `FrameDomain`s, `SpawnEdge`s, and `JoinEdge`s.
[[nodiscard]] MergedSpawnDomainsResult coro_spawn_finalize_and_merge(
    luisa::vector<CompiledCoroDomainData> &domains,
    SpawnTokenAllocator &token_allocator) noexcept;

// Clone a compiled domain's continuation definitions (plus their transitive
// callee callables and external declarations) into `root_module`.
void coro_spawn_clone_domain_continuations_into_root_module(
    xir::Module *root_module,
    const CompiledCoroDomainData &domain,
    luisa::vector<const xir::FunctionDefinition *> &in_out_continuation_defs) noexcept;

}// namespace luisa::compute::detail
