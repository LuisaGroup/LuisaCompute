#pragma once

#include "coro_spawn_lower.h"

#include <cstddef>
#include <cstdint>

#include <luisa/ast/type.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/coro.h>
#include <luisa/xir/module.h>
#include <luisa/xir/special_register.h>

namespace luisa::compute::detail {

struct ScalarLeafDesc {
    luisa::vector<uint32_t> access_chain;
    const Type *logical_type{nullptr};
    const Type *carrier_type{nullptr};
    bool widened_bool{false};
};

struct SpawnCaptureDesc {
    xir::Value *value{nullptr};
    luisa::string name;
    const Type *type{nullptr};
    bool is_lvalue{false};
    bool is_resource{false};
    bool replayable{false};
};

struct SpawnJobDesc {
    luisa::string name;
    xir::BasicBlock *entry{nullptr};
    luisa::vector<xir::BasicBlock *> blocks;
    luisa::unordered_set<const xir::BasicBlock *> members;
    luisa::vector<xir::AllocaInst *> locals;
    luisa::vector<uint32_t> capture_indices;
};

struct SpawnSiteDesc {
    xir::SpawnInst *group{nullptr};
    luisa::vector<SpawnCaptureDesc> captures;
    luisa::vector<SpawnJobDesc> jobs;
};

[[nodiscard]] SpawnSiteDesc find_spawn_site(xir::FunctionDefinition *def) noexcept;

[[nodiscard]] luisa::vector<ScalarLeafDesc> flatten_type_leaves(const Type *type) noexcept;

[[nodiscard]] xir::AllocaInst *create_local_alloca(
    xir::FunctionDefinition *def,
    const Type *type,
    luisa::string_view name) noexcept;

[[nodiscard]] xir::AllocaInst *create_dedicated_alloca(
    xir::FunctionDefinition *def,
    const Type *type,
    luisa::string_view name,
    bool shared_read = false) noexcept;

[[nodiscard]] xir::Value *make_leaf_pointer(
    xir::Module *module,
    xir::XIRBuilder &b,
    xir::Value *base_ptr,
    const ScalarLeafDesc &leaf) noexcept;

[[nodiscard]] xir::Value *encode_leaf_to_carrier(
    xir::Module *module,
    xir::XIRBuilder &b,
    xir::Value *raw_val,
    bool widened_bool) noexcept;

[[nodiscard]] xir::Value *decode_carrier_to_leaf(
    xir::Module *module,
    xir::XIRBuilder &b,
    xir::Value *carrier_val,
    bool widened_bool) noexcept;

[[nodiscard]] luisa::vector<xir::BasicBlock *> collect_all_blocks_rpo(
    xir::FunctionDefinition *def) noexcept;

struct ResolvedLvalueTarget {
    xir::AllocaInst *alloca{nullptr};
    luisa::vector<uint32_t> path;
    bool exact{true};
};

[[nodiscard]] ResolvedLvalueTarget resolve_lvalue_target(xir::Value *val) noexcept;

struct CaptureLeafAccess {
    // Nonzero bits indicate possible reads. Only matching bits indicate the
    // same kind of materialization in different tasks.
    static constexpr uint8_t projected = 1u;
    static constexpr uint8_t indexed = 2u;
    luisa::vector<uint8_t> read_leaves;
    luisa::vector<uint8_t> write_leaves;
    luisa::vector<uint8_t> seed;
    luisa::vector<uint8_t> publish;

    [[nodiscard]] bool needs_input(size_t leaf) const noexcept {
        return write_leaves[leaf] ? seed[leaf] != 0u : read_leaves[leaf] != 0u;
    }
};

void analyze_job_capture_accesses(
    const SpawnJobDesc &job,
    luisa::span<const SpawnCaptureDesc> site_captures,
    luisa::span<const luisa::vector<ScalarLeafDesc>> capture_leaves,
    luisa::vector<CaptureLeafAccess> &out_access_by_capture) noexcept;

[[nodiscard]] bool coalesce_tasks(
    const SpawnSiteDesc &site,
    luisa::span<const luisa::vector<ScalarLeafDesc>> leaves,
    luisa::span<const luisa::vector<CaptureLeafAccess>> access,
    bool fuse_tasks) noexcept;

// Compute initial values and live-out values only after conflicting
// accesses have been grouped. Preserve the unpruned hazard masks above.
void plan_task_transfers(
    xir::FunctionDefinition *parent_def, const SpawnSiteDesc &site,
    size_t first_child, luisa::span<const luisa::vector<ScalarLeafDesc>> leaves,
    luisa::span<luisa::vector<CaptureLeafAccess>> accesses) noexcept;

struct XIRModuleCloneContext {
    xir::Module *src_module{nullptr};
    xir::Module *dst_module{nullptr};
    xir::CoroTokenAllocator *token_allocator{nullptr};
    luisa::unordered_map<const xir::Function *, xir::Function *> func_map;
    luisa::unordered_map<const xir::Constant *, xir::Constant *> const_map;
    luisa::unordered_map<const xir::Undefined *, xir::Undefined *> undef_map;
    luisa::unordered_map<xir::DerivedSpecialRegisterTag, xir::SpecialRegister *> sreg_map;
    bool remap_cloned_coro_tokens{true};

    [[nodiscard]] xir::Function *get_or_clone_function(const xir::Function *src_fn) noexcept;
    [[nodiscard]] xir::Value *resolve_global_value(const xir::Value *v) noexcept;
};

struct LocalCloneResolver final : xir::InstructionCloneValueResolver {
    XIRModuleCloneContext *ctx{nullptr};
    luisa::unordered_map<const xir::Value *, xir::Value *> value_map;

    xir::Value *resolve(const xir::Value *value) noexcept override;
};

void clone_task_region(
    XIRModuleCloneContext &ctx,
    LocalCloneResolver &resolver,
    xir::FunctionDefinition *dst_fn,
    const SpawnJobDesc &job,
    xir::BasicBlock *continuation,
    xir::BasicBlock *entry,
    xir::BasicBlock *exit) noexcept;

void erase_dead_callables(
    xir::Module *module,
    xir::Function *root_func) noexcept;

}// namespace luisa::compute::detail
