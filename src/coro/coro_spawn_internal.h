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

[[nodiscard]] bool is_spawn_helper_function(const xir::Function *f) noexcept;

struct ScalarLeafDesc {
    luisa::vector<uint32_t> access_chain;
    const Type *logical_type{nullptr};
    const Type *carrier_type{nullptr};
    bool widened_bool{false};
};

struct SpawnCaptureDesc {
    luisa::string name;
    const Type *type{nullptr};
    bool is_lvalue{false};
    bool is_resource{false};
};

struct SpawnJobDesc {
    luisa::string name;
    xir::Function *job_callable{nullptr};
    uint32_t job_index{0u};
    luisa::vector<uint32_t> capture_indices;
};

struct SpawnSiteDesc {
    luisa::string name;
    xir::Function *site_callable{nullptr};
    luisa::vector<SpawnCaptureDesc> captures;
    luisa::vector<SpawnJobDesc> jobs;
};

[[nodiscard]] SpawnSiteDesc inspect_spawn_site_callable(xir::Function *site_fn) noexcept;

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
    bool exact_path{true};
};

[[nodiscard]] ResolvedLvalueTarget resolve_lvalue_target(xir::Value *val) noexcept;

struct CaptureLeafAccess {
    luisa::vector<uint8_t> read_leaves;
    luisa::vector<uint8_t> write_leaves;
    bool read_resource{false};
    bool write_resource{false};
};

void analyze_job_capture_accesses(
    xir::Function *job_fn,
    luisa::span<const SpawnCaptureDesc> site_captures,
    luisa::span<const uint32_t> job_capture_indices,
    luisa::span<const luisa::vector<ScalarLeafDesc>> capture_leaves,
    luisa::vector<CaptureLeafAccess> &out_access_by_capture) noexcept;

struct PostSpawnUsage {
    luisa::unordered_map<const xir::AllocaInst *, luisa::vector<uint8_t>> leaf_used_after;
    luisa::unordered_set<const xir::Value *> used_resources;
    luisa::unordered_set<const xir::Value *> written_resources;
};

[[nodiscard]] PostSpawnUsage analyze_post_spawn_usage(
    xir::FunctionDefinition *parent_def,
    xir::CallInst *site_call,
    luisa::span<const SpawnCaptureDesc> captures,
    luisa::span<xir::Value *const> parent_operands,
    luisa::span<const luisa::vector<ScalarLeafDesc>> capture_leaves) noexcept;

struct XIRModuleCloneContext {
    xir::Module *src_module{nullptr};
    xir::Module *dst_module{nullptr};
    SpawnTokenAllocator *token_allocator{nullptr};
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

void clone_block_instructions_with_remap(
    XIRModuleCloneContext &ctx,
    LocalCloneResolver &resolver,
    xir::FunctionDefinition *dst_fn,
    const xir::FunctionDefinition *src_fn,
    xir::BasicBlock *dst_entry_bb,
    xir::BasicBlock *return_target_bb,
    luisa::span<xir::Value *const> arg_replacements,
    bool clone_allocas_to_body_head) noexcept;

[[nodiscard]] xir::CoroSuspendInst *clone_suspend_with_token(
    xir::CoroSuspendInst *sp,
    uint32_t new_token) noexcept;

[[nodiscard]] xir::CoroResumeInst *clone_resume_with_token(
    xir::CoroResumeInst *rs,
    uint32_t new_token) noexcept;

void erase_spawn_helpers_and_dead_callables(
    xir::Module *module,
    xir::Function *root_func) noexcept;

}// namespace luisa::compute::detail
